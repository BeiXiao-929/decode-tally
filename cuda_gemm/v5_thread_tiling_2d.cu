// V5 二维 thread tiling。8×8 是 64 acc + 16 frag 塞进 168 regs 的最大平方块
// 512³ 只有 16 个 block，24 SM 空 8 个，那格偏低不是实现错
#include "gemm_harness.h"

namespace {
constexpr int BM = 128;
constexpr int BN = 128;
constexpr int BK = 8;
constexpr int TM = 8;
constexpr int TN = 8;
constexpr int THREADS_X = BN / TN;
constexpr int THREADS_Y = BM / TM;
constexpr int NTHREADS = THREADS_X * THREADS_Y;
constexpr int A_ELEMS = BM * BK;
constexpr int B_ELEMS = BK * BN;
constexpr int A_PER_THREAD = A_ELEMS / NTHREADS;
constexpr int B_PER_THREAD = B_ELEMS / NTHREADS;
}  // namespace

__global__ void sgemm_v5(const float* __restrict__ A,
                         const float* __restrict__ B,
                         float* __restrict__ C,
                         int M, int N, int K) {
    // 8 KB：As 4 KB + Bs 4 KB，可放 12 个，限制 occupancy 的是寄存器
    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * THREADS_X + tx;

    const int c_row = blockIdx.y * BM + ty * TM;
    const int c_col = blockIdx.x * BN + tx * TN;

    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;

    const int k_tiles = (K + BK - 1) / BK;

    for (int t = 0; t < k_tiles; ++t) {
        const int k0 = t * BK;

        // A 侧只算部分合并：warp 内 8 个 float 连续，V6 才按 float4 铺开
#pragma unroll
        for (int i = 0; i < A_PER_THREAD; ++i) {
            const int idx = tid + i * NTHREADS;
            const int r = idx / BK;
            const int c = idx % BK;
            const int gr = blockIdx.y * BM + r;
            As[r][c] = (gr < M && (k0 + c) < K) ? A[gr * K + k0 + c] : 0.0f;
        }

        // B 侧完美合并：warp 内 32 个 float 连续，128 B 一个事务
#pragma unroll
        for (int i = 0; i < B_PER_THREAD; ++i) {
            const int idx = tid + i * NTHREADS;
            const int r = idx / BN;
            const int c = idx % BN;
            const int gc = blockIdx.x * BN + c;
            Bs[r][c] = ((k0 + r) < K && gc < N) ? B[(k0 + r) * N + gc] : 0.0f;
        }

        __syncthreads();

        // 16 LDS 喂 64 FFMA，V3 是 2:1 —— 全部收益在这
        // a[]/b[] 必须留在 k 循环外，写进 unroll 体内会 8 份 × 16 = 128 regs，必 spill
        float a[TM];
        float b[TN];
#pragma unroll
        for (int k = 0; k < BK; ++k) {
#pragma unroll
            for (int i = 0; i < TM; ++i) a[i] = As[ty * TM + i][k];
#pragma unroll
            for (int j = 0; j < TN; ++j) b[j] = Bs[k][tx * TN + j];
#pragma unroll
            for (int i = 0; i < TM; ++i) {
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    acc[i][j] += a[i] * b[j];
                }
            }
        }

        __syncthreads();
    }

    // 只有这里判边界，提前 return 会破坏 syncthreads 到达一致性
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

int main(int argc, char** argv) {
    GemmOptions o;
    const int rc = parse_args(argc, argv, o, "v5_thread_tiling_2d");
    if (rc != 0) return rc == 1 ? 0 : rc;

    return run_benchmark("v5_thread_tiling_2d", o,
                         [](const float* A, const float* B, float* C,
                            int M, int N, int K) {
                             dim3 block(THREADS_X, THREADS_Y);
                             dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
                             sgemm_v5<<<grid, block>>>(A, B, C, M, N, K);
                         });
}
