// V6 float4。省的是指令数不是字节数，LSU issue 压力降 56%，带宽一点没省
// 实测 0.94× vs V5，负结果；float4 的真价值是给 V7 的 cp.async 铺路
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
constexpr int A_PER_THREAD = (BM * BK) / NTHREADS;
constexpr int B_PER_THREAD = (BK * BN) / NTHREADS;
// TODO: A_VEC / B_VEC 声明后没用过，-Wunused 会报，确认是留着还是删
constexpr int A_VEC = (BM * BK / 4) / NTHREADS;
constexpr int B_VEC = (BK * BN / 4) / NTHREADS;
}  // namespace

__global__ void sgemm_v6(const float* __restrict__ A,
                         const float* __restrict__ B,
                         float* __restrict__ C,
                         int M, int N, int K) {
    // 16 B 对齐必须显式写，否则换尺寸后偶发 misaligned
    __shared__ __align__(16) float As[BM][BK];
    __shared__ __align__(16) float Bs[BK][BN];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * THREADS_X + tx;

    const int block_row = blockIdx.y * BM;
    const int block_col = blockIdx.x * BN;
    const int c_row = block_row + ty * TM;
    const int c_col = block_col + tx * TN;

    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;

    const int k_tiles = (K + BK - 1) / BK;

    // K、N 都要 4 的倍数，任何 (row*K+col) 才对齐；不满足走标量，别强上
    const bool vec_ok = ((K & 3) == 0) && ((N & 3) == 0);

    float a[TM];
    float b[TN];

    for (int t = 0; t < k_tiles; ++t) {
        const int k0 = t * BK;

        if (vec_ok) {
            // e = tid*4 保证 4 个 float 落同一行（BK=8 ⇒ c ∈ {0,4}）
            {
                const int e = tid * 4;
                const int r = e / BK;
                const int c = e % BK;
                const int gr = block_row + r;
                if (gr < M && (k0 + c + 3) < K) {
                    *reinterpret_cast<float4*>(&As[r][c]) =
                        *reinterpret_cast<const float4*>(&A[gr * K + k0 + c]);
                } else {
                    // float4 跨边界时逐元素填，越界给 0
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        As[r][c + q] = (gr < M && (k0 + c + q) < K)
                                           ? A[gr * K + k0 + c + q]
                                           : 0.0f;
                    }
                }
            }
            {
                const int e = tid * 4;
                const int r = e / BN;
                const int c = e % BN;
                const int gc = block_col + c;
                if ((k0 + r) < K && (gc + 3) < N) {
                    *reinterpret_cast<float4*>(&Bs[r][c]) =
                        *reinterpret_cast<const float4*>(&B[(k0 + r) * N + gc]);
                } else {
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        Bs[r][c + q] = ((k0 + r) < K && (gc + q) < N)
                                           ? B[(k0 + r) * N + gc + q]
                                           : 0.0f;
                    }
                }
            }
        } else {
            // 标量 fallback，与 V5 逐行相同
#pragma unroll
            for (int i = 0; i < A_PER_THREAD; ++i) {
                const int idx = tid + i * NTHREADS;
                const int r = idx / BK;
                const int c = idx % BK;
                const int gr = block_row + r;
                As[r][c] = (gr < M && (k0 + c) < K) ? A[gr * K + k0 + c] : 0.0f;
            }
#pragma unroll
            for (int i = 0; i < B_PER_THREAD; ++i) {
                const int idx = tid + i * NTHREADS;
                const int r = idx / BN;
                const int c = idx % BN;
                const int gc = block_col + c;
                Bs[r][c] = ((k0 + r) < K && gc < N) ? B[(k0 + r) * N + gc] : 0.0f;
            }
        }

        __syncthreads();

        // a[] 跨行（stride=BK）没法向量化，b[] 两次 LDS.128
        // b[] 只依赖 SMEM 对齐，与 K/N 无关，不用走 vec_ok 分支
#pragma unroll
        for (int k = 0; k < BK; ++k) {
#pragma unroll
            for (int i = 0; i < TM; ++i) a[i] = As[ty * TM + i][k];

            const float4* bp =
                reinterpret_cast<const float4*>(&Bs[k][tx * TN]);
            const float4 b0 = bp[0];
            const float4 b1 = bp[1];
            b[0] = b0.x; b[1] = b0.y; b[2] = b0.z; b[3] = b0.w;
            b[4] = b1.x; b[5] = b1.y; b[6] = b1.z; b[7] = b1.w;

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
    const int rc = parse_args(argc, argv, o, "v6_vectorized");
    if (rc != 0) return rc == 1 ? 0 : rc;

    return run_benchmark("v6_vectorized", o,
                         [](const float* A, const float* B, float* C,
                            int M, int N, int K) {
                             dim3 block(THREADS_X, THREADS_Y);
                             dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
                             sgemm_v6<<<grid, block>>>(A, B, C, M, N, K);
                         });
}
