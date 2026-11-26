// =============================================================================
// v7_double_buffer.cu —— V7 双缓冲 + cp.async（16 B 粒度）
//
// 文件职责
// --------
// 在 V6 的 float4 向量化之上做软件流水：算 tile t 的同时把 tile t+1 搬进来。
//
// 版本沿革（这条很重要，V7 的第一版是负结果）
// ------------------------------------------
// 第一版直接用 4 B 粒度的 cp.async，结果比 V5 慢 5.3%–10.3%。原因不是
// "双缓冲没用"，而是**粒度选错**：每线程每 k-tile 发 8 条各搬 4 B 的 cp.async，
// 而 cp.async 的 DMA 通道按 32B/128B 工作，4 B 只用掉 1/8 的通道能力，
// 效率反低于普通 LDG+STS。本版改成 16 B（每条 cp.async 搬一个 float4），
// 指令数从 8 条降到 2 条，通道利用率才满。
//
// ⇒ 结论：**双缓冲必须配合向量化**。顺序应该是 V6 在前、V7 在后；
//    两个各自有效的技术，顺序反了会互相抵消。
//
// 核心改动 vs V6
// --------------
// SMEM 开两份（As[2][BM][BK] + Bs[2][BK][BN]，共 16 KB），K 方向循环变成流水：
//   预载 stage0 → commit
//   循环 t：issue load(t+1) → commit → wait_prior(1) → __syncthreads
//           → 在 buf[t&1] 上算 → __syncthreads
// 载入用 `__pipeline_memcpy_async(dst, src, 16)`，绕过寄存器、不阻塞线程。
//
// 三个必须写对的地方（双缓冲的经典坑）
// ------------------------------------
// 1) wait_prior 的参数：(1) 表示"等到只剩 1 组未完成"。写成 (0) 会让每轮都等
//    最慢那次，双缓冲等于没做。最后一轮不再预取，才写 (0)。
// 2) compute 之后的 __syncthreads 不能省：第 t 轮读 buf[t&1]，第 t+1 轮的
//    load 写的正是 buf[(t+2)&1] = buf[t&1]。算得快的线程会覆盖别人还没读的数据。
// 3) 边界不能靠 cp.async：它没有条件拷贝。越界走 else 直接写 0（普通 STS）。
//    两者混用安全——地址不竞争，wait_prior + syncthreads 后都可见。
//
// 对齐前提（与 V6 相同）
// --------------------
// 16 B 拷贝要求 `(row*K + col) % 4 == 0`，即 **K 与 N 都是 4 的倍数**。
// 不满足时退回 4 B 的 cp.async 路径（仍有双缓冲，但通道利用率低）。
//
// 预期硬件事实
// ------------
// - long_scoreboard（等全局内存）下降——这是本版唯一要证明的事
// - LDGSTS 数量应从 16（4 B×16）降到 4（16 B×4：预载 2 + 循环 2）
// - SMEM 翻倍到 16 KB，但 sm_89 有 100 KB，限制仍是 168 个寄存器
// - 预期 GFLOPS@2048 相对 V6 提升 3%–10%
//
// TODO
// ----
// [x] 16 B 粒度的 cp.async + 对齐检查
// [x] 4 B 标量路径保留为 fallback
// [ ] 记录 LDGSTS 数量，确认从 16 降到 4
// [ ] 若收益仍 < 3%，说明 V6 已把延迟藏住，如实写成负结果
//
// 验收标准
// --------
// - error_cnt == 0
// - LDGSTS 计数 = 4（不是 16）
// - GFLOPS@2048 ≥ V6 的 1.03 倍
// =============================================================================
#include "gemm_harness.h"
// 无条件 include：cuda_pipeline.h 对 host 编译无害，只有 device 侧才用
// __pipeline_* 的实现。条件 include 会让 host pass 看不到声明。
#include <cuda_pipeline.h>

// cp.async 是 Ampere（sm_80）引入的；更老的架构退回同步拷贝（结果正确，
// 但丧失重叠能力）。__CUDA_ARCH__ 只在 device pass 定义，host pass 走 0 分支。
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
constexpr int THREADS_X = BN / TN;                 // 16
constexpr int THREADS_Y = BM / TM;                 // 16
constexpr int NTHREADS = THREADS_X * THREADS_Y;    // 256
constexpr int A_PER_THREAD = (BM * BK) / NTHREADS; // 4（标量 fallback 用）
constexpr int B_PER_THREAD = (BK * BN) / NTHREADS; // 4
}  // namespace

// 16 B 拷贝：整块在界内走 cp.async(16)，否则逐元素填（含 0）。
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

// 4 B 拷贝：K/N 不是 4 的倍数时的 fallback。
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

// 向量化路径：每线程发 1 条 A + 1 条 B 的 16 B 拷贝（共 2 条，V5 是 8 条）。
__device__ __forceinline__ void issue_tile_vec(float (*As)[BK], float (*Bs)[BN],
                                               const float* __restrict__ A,
                                               const float* __restrict__ B,
                                               int M, int N, int K, int k0,
                                               int block_row, int block_col,
                                               int tid) {
    {
        const int e = tid * 4;   // 4 个连续 float，落在同一行内（BK=8）
        const int r = e / BK;
        const int c = e % BK;
        const int gr = block_row + r;
        const bool ok = (gr < M) && ((k0 + c + 3) < K);
        if (ok) {
            copy4_or_zero(&As[r][c], &A[gr * K + k0 + c], true);
        } else {
            // 边界：逐元素，越界填 0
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

// 标量路径（fallback）：与 V5 相同，每线程 4 个 A + 4 个 B。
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
    // 2 份 × (4 KB + 4 KB) = 16 KB。sm_89 有 100 KB/SM，可放 6 个，
    // 所以 SMEM 翻倍不构成新限制——限制仍是 168 个寄存器。
    // __align__(16) 是 float4 / cp.async(16) 的硬要求。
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

    // 预载 stage 0 并提交：pipeline 里 1 组未完成。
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
            __pipeline_commit();      // 2 组未完成（t 与 t+1）
            __pipeline_wait_prior(1); // 只等 t，t+1 继续在后台跑
#endif
        } else {
#if V7_HAS_CPASYNC
            __pipeline_wait_prior(0); // 最后一轮没有后续预取，全等
#endif
        }

        // 数据可见性 + 保证上一轮 compute 已结束
        __syncthreads();

        // 与 V6 相同：a[] 标量（跨行），b[] 两次 LDS.128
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

        // 必须：下一轮的 copy 会写回 buf[cur]，得等所有线程都算完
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
                             dim3 block(THREADS_X, THREADS_Y);   // (16,16)
                             dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
                             sgemm_v7<<<grid, block>>>(A, B, C, M, N, K);
                         });
}
