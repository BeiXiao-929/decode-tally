// V7 双缓冲。4 B 粒度的 cp.async 比 V5 慢 5.3–10.3%，16 B 才转正
// 双缓冲必须配向量化，顺序反了互相抵消
#include "gemm_harness.h"
// 无条件 include：条件包含会让 host pass 看不到 __pipeline_* 声明
#include <cuda_pipeline.h>

// cp.async 是 sm_80 起；更老的卡退回同步拷贝，正确但没重叠
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#define V7_HAS_CPASYNC 1
#else
#define V7_HAS_CPASYNC 0
#endif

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
}  // namespace

// 整块在界内走 cp.async(16)，否则逐元素填 0
// TODO: in_range 三处调用全传 true，else 分支是死代码；删参数要动调用点
__device__ __forceinline__ void copy4_or_zero(float* dst, const float* src,
                                              bool in_range) {
#if V7_HAS_CPASYNC
    if (in_range) {
        __pipeline_memcpy_async(dst, src, 16);
    } else {
#pragma unroll
        for (int q = 0; q < 4; ++q) dst[q] = 0.0f;
    }
#else
    if (in_range) {
        *reinterpret_cast<float4*>(dst) =
            *reinterpret_cast<const float4*>(src);
    } else {
#pragma unroll
        for (int q = 0; q < 4; ++q) dst[q] = 0.0f;
    }
#endif
}

// 4 B 路径：K/N 不是 4 倍数时用
__device__ __forceinline__ void copy1_or_zero(float* dst, const float* src,
                                             bool valid) {
#if V7_HAS_CPASYNC
    if (valid) {
        __pipeline_memcpy_async(dst, src, sizeof(float));
    } else {
        *dst = 0.0f;
    }
#else
    *dst = valid ? *src : 0.0f;
#endif
}

// 向量化载入：每线程 1 条 A + 1 条 B，共 2 条（V5 是 8 条）
__device__ __forceinline__ void issue_tile_vec(float (*As)[BK], float (*Bs)[BN],
                                               const float* __restrict__ A,
                                               const float* __restrict__ B,
                                               int M, int N, int K, int k0,
                                               int block_row, int block_col,
                                               int tid) {
    {
        const int e = tid * 4;
        const int r = e / BK;
        const int c = e % BK;
        const int gr = block_row + r;
        const bool ok = (gr < M) && ((k0 + c + 3) < K);
        if (ok) {
            copy4_or_zero(&As[r][c], &A[gr * K + k0 + c], true);
        } else {
            // cp.async 没有条件拷贝，越界只能普通 STS 填 0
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
        const bool ok = ((k0 + r) < K) && ((gc + 3) < N);
        if (ok) {
            copy4_or_zero(&Bs[r][c], &B[(k0 + r) * N + gc], true);
        } else {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                Bs[r][c + q] = ((k0 + r) < K && (gc + q) < N)
                                   ? B[(k0 + r) * N + gc + q]
                                   : 0.0f;
            }
        }
    }
}

// 标量路径：与 V5 相同，每线程 4 个 A + 4 个 B
__device__ __forceinline__ void issue_tile_scalar(
        float (*As)[BK], float (*Bs)[BN], const float* __restrict__ A,
        const float* __restrict__ B, int M, int N, int K, int k0,
        int block_row, int block_col, int tid) {
#pragma unroll
    for (int i = 0; i < A_PER_THREAD; ++i) {
        const int idx = tid + i * NTHREADS;
        const int r = idx / BK;
        const int c = idx % BK;
        const int gr = block_row + r;
        copy1_or_zero(&As[r][c], &A[gr * K + k0 + c],
                      (gr < M) && ((k0 + c) < K));
    }
#pragma unroll
    for (int i = 0; i < B_PER_THREAD; ++i) {
        const int idx = tid + i * NTHREADS;
        const int r = idx / BN;
        const int c = idx % BN;
        const int gc = block_col + c;
        copy1_or_zero(&Bs[r][c], &B[(k0 + r) * N + gc],
                      ((k0 + r) < K) && (gc < N));
    }
}

__global__ void sgemm_v7(const float* __restrict__ A,
                         const float* __restrict__ B,
                         float* __restrict__ C,
                         int M, int N, int K) {
    // SMEM 翻倍到 16 KB，100 KB/SM 够放 6 个，限制是寄存器（185）
    __shared__ __align__(16) float As[2][BM][BK];
    __shared__ __align__(16) float Bs[2][BK][BN];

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
    const bool vec_ok = ((K & 3) == 0) && ((N & 3) == 0);

    if (vec_ok) {
        issue_tile_vec(As[0], Bs[0], A, B, M, N, K, 0, block_row, block_col, tid);
    } else {
        issue_tile_scalar(As[0], Bs[0], A, B, M, N, K, 0, block_row, block_col, tid);
    }
#if V7_HAS_CPASYNC
    __pipeline_commit();
#endif

    float a[TM];
    float b[TN];

    for (int t = 0; t < k_tiles; ++t) {
        const int cur = t & 1;
        const int nxt = (t + 1) & 1;

        if (t + 1 < k_tiles) {
            if (vec_ok) {
                issue_tile_vec(As[nxt], Bs[nxt], A, B, M, N, K, (t + 1) * BK,
                               block_row, block_col, tid);
            } else {
                issue_tile_scalar(As[nxt], Bs[nxt], A, B, M, N, K, (t + 1) * BK,
                                  block_row, block_col, tid);
            }
#if V7_HAS_CPASYNC
            __pipeline_commit();
            // 填 0 就退化成逐轮等最慢那次，双缓冲白做
            __pipeline_wait_prior(1);
#endif
        } else {
#if V7_HAS_CPASYNC
            __pipeline_wait_prior(0);  // 末轮没有后续预取，全等
#endif
        }

        // 数据可见 + 上一轮 compute 必须结束
        __syncthreads();

#pragma unroll
        for (int k = 0; k < BK; ++k) {
#pragma unroll
            for (int i = 0; i < TM; ++i) a[i] = As[cur][ty * TM + i][k];

            const float4* bp =
                reinterpret_cast<const float4*>(&Bs[cur][k][tx * TN]);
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

        // 不能省：下一轮 copy 写的正是 buf[cur]，算快的线程会盖掉别人还没读的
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
    const int rc = parse_args(argc, argv, o, "v7_double_buffer");
    if (rc != 0) return rc == 1 ? 0 : rc;

    return run_benchmark("v7_double_buffer", o,
                         [](const float* A, const float* B, float* C,
                            int M, int N, int K) {
                             dim3 block(THREADS_X, THREADS_Y);
                             dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
                             sgemm_v7<<<grid, block>>>(A, B, C, M, N, K);
                         });
}
