// V8 Warp Tiling + Shared Memory Padding。
// 设计目的：
//   1) Warp 内按 4x8 线程划分 32x32 子块，单线程负责 TM=8 x TN=4（32 个累加器，
//      累加寄存器减半以缓解 V5/V7 的 168-185 regs 压力，目标提升 occupancy）；
//   2) As 转置存储并做 +4 float padding（As[BK][BM + 4]），Bs 行末 +4 padding
//      （Bs[BK][BN + 4]），消除 SMEM bank conflict 并保持 16B 对齐（支持 LDS.128）。
#include "gemm_harness.h"

namespace {
constexpr int BM = 128;
constexpr int BN = 64;
constexpr int BK = 16;

constexpr int WARPS_M = 4;
constexpr int WARPS_N = 2;
constexpr int WM = BM / WARPS_M;  // 32
constexpr int WN = BN / WARPS_N;  // 32

constexpr int THREADS_PER_WARP_M = 4;
constexpr int THREADS_PER_WARP_N = 8;
constexpr int TM = WM / THREADS_PER_WARP_M;  // 8
constexpr int TN = WN / THREADS_PER_WARP_N;  // 4

constexpr int NTHREADS = WARPS_M * WARPS_N * 32;  // 256
constexpr int SMEM_PAD = 4;  // 16 B 对齐，错开 32-bank 冲突
}  // namespace

__global__ void sgemm_v8(const float* __restrict__ A,
                         const float* __restrict__ B,
                         float* __restrict__ C,
                         int M, int N, int K) {
    // 总 SMEM：16*(132 + 68)*4B = 12.8 KB
    __shared__ __align__(16) float As[BK][BM + SMEM_PAD];
    __shared__ __align__(16) float Bs[BK][BN + SMEM_PAD];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    const int warp_m = warp_id / WARPS_N;
    const int warp_n = warp_id % WARPS_N;
    const int lane_m = lane_id / THREADS_PER_WARP_N;
    const int lane_n = lane_id % THREADS_PER_WARP_N;

    const int block_row = blockIdx.y * BM;
    const int block_col = blockIdx.x * BN;
    const int row_base = warp_m * WM + lane_m * TM;
    const int col_base = warp_n * WN + lane_n * TN;

    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;

    float a_reg[TM];
    float b_reg[TN];

    const int k_tiles = (K + BK - 1) / BK;
    for (int t = 0; t < k_tiles; ++t) {
        const int k0 = t * BK;

        // A: 128 x 16 = 2048 元素，256 线程每线程搬 8 个，转置写入 As[c][r]
#pragma unroll
        for (int i = 0; i < (BM * BK) / NTHREADS; ++i) {
            const int idx = tid + i * NTHREADS;
            const int r = idx / BK;
            const int c = idx % BK;
            const int gr = block_row + r;
            const int gk = k0 + c;
            As[c][r] = (gr < M && gk < K) ? A[gr * K + gk] : 0.0f;
        }

        // B: 16 x 64 = 1024 元素，256 线程每线程搬 4 个（warp 内连续合并访存）
#pragma unroll
        for (int i = 0; i < (BK * BN) / NTHREADS; ++i) {
            const int idx = tid + i * NTHREADS;
            const int r = idx / BN;
            const int c = idx % BN;
            const int gk = k0 + r;
            const int gc = block_col + c;
            Bs[r][c] = (gk < K && gc < N) ? B[gk * N + gc] : 0.0f;
        }

        __syncthreads();

#pragma unroll
        for (int k = 0; k < BK; ++k) {
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                a_reg[i] = As[k][row_base + i];
            }
            const float4 b4 = *reinterpret_cast<const float4*>(&Bs[k][col_base]);
            b_reg[0] = b4.x;
            b_reg[1] = b4.y;
            b_reg[2] = b4.z;
            b_reg[3] = b4.w;

#pragma unroll
            for (int i = 0; i < TM; ++i) {
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    acc[i][j] += a_reg[i] * b_reg[j];
                }
            }
        }

        __syncthreads();
    }

    const int c_row = block_row + row_base;
    const int c_col = block_col + col_base;
    if (c_col + 3 < N && (c_col & 3) == 0 && (N & 3) == 0) {
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            const int r = c_row + i;
            if (r < M) {
                float4 out4 = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
                *reinterpret_cast<float4*>(&C[r * N + c_col]) = out4;
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            const int r = c_row + i;
            if (r >= M) continue;
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                const int c = c_col + j;
                if (c < N) {
                    C[r * N + c] = acc[i][j];
                }
            }
        }
    }
}

int main(int argc, char** argv) {
    GemmOptions o;
    const int rc = parse_args(argc, argv, o, "v8_warp_tiling");
    if (rc != 0) return rc == 1 ? 0 : rc;

    return run_benchmark("v8_warp_tiling", o,
                         [](const float* A, const float* B, float* C,
                            int M, int N, int K) {
                             dim3 block(NTHREADS);
                             dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
                             sgemm_v8<<<grid, block>>>(A, B, C, M, N, K);
                         });
}
