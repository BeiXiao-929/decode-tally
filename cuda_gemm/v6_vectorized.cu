// =============================================================================
// v6_vectorized.cu —— V6 float4 向量化（128-bit 访存）
//
// 文件职责
// --------
// 把标量 float 访存换成 float4（128 bit），指令数降到 1/4。
//
// **必须说清的一件事**：向量化减少的是**指令数**，不是**字节数**。
// 搬的还是那么多数据，只是用更少的指令搬。如果报告里写"向量化省带宽"，
// 第一个追问就会崩——带宽没变，变的是 LSU 的 issue 压力。
//
// 核心改动 vs V5
// --------------
// 1) global → SMEM：V5 每线程搬 4 个 A + 4 个 B（共 8 条 LDG + 8 条 STS），
//    本版改成 1 个 float4 + 1 个 float4（共 2 条 LDG.128 + 2 条 STS.128）。
// 2) SMEM → 寄存器：`b[]` 的 8 次标量读改成 2 次 LDS.128。
// 3) `a[]` 仍是 8 次标量读——因为 `As[ty*8+i][k]` 是**跨行**访问（stride=BK），
//    不连续，无法向量化。要向量化它必须把 As 转置成 `As_T[BK][BM]`，
//    那会连带改变 global→SMEM 的写入模式，属 V8 的范围。
//
// 指令账（每线程每 k-tile）
// ------------------------
//               V5              V6
// global load    8 LDG           2 LDG.128
// smem store     8 STS           2 STS.128
// smem load     16 LDS          10 LDS（a 8 标量 + b 2×LDS.128）
// FFMA          64              64
// 访存类合计     32              14        ← 降 56%
//
// 对齐前提（这是本版唯一的正确性风险）
// ----------------------------------
// float4 要求 16 B 对齐。检查两处：
//   SMEM：`__align__(16)` 修饰 + 每行宽度是 4 的倍数（BK=8、BN=128 均满足）
//   global：`(row*K + col) % 4 == 0`，需要 **K 与 N 都是 4 的倍数**
// 不满足时（例如 K=35）必须退回标量路径，否则会 misaligned address 崩掉。
// benchmark 的 512/1024/2048 都满足，但 kernel 必须自己检查——这是"能跑"
// 与"只在我测过的形状上能跑"的区别。
//
// 预期硬件事实
// ------------
// - l1tex__t_requests_pipe_lsu_mem_global_op_ld 数量下降约 4 倍
// - sectors/request 保持不变（合并性没变，只是打包了）——若这列变了说明改错了
// - V5 的 SMEM(46%) 与 FFMA(46%) 都未饱和，所以本版收益主要来自
//   「少发指令 → FFMA 更密集」，预期 +5%～15%，不会是大跳
//
// TODO
// ----
// [x] global→SMEM 与 b[] 的 float4 化
// [x] 对齐检查 + 标量 fallback（K/N 非 4 倍数时不崩）
// [ ] 若收益 < 5%，说明 LSU 不是瓶颈，如实写进报告
// [ ] （属 V8）把 As 转置成 As_T[BK][BM] 以向量化 a[] 的读取
//
// 验收标准
// --------
// - error_cnt == 0（float4 不改变求和顺序，误差应与 V5 逐位相同）
// - GFLOPS@2048 ≥ V5 的 1.05 倍（V5 = 5136.9 ⇒ 目标 > 5390）
// =============================================================================
#include "gemm_harness.h"

namespace {
constexpr int BM = 128;
constexpr int BN = 128;
constexpr int BK = 8;
constexpr int TM = 8;
constexpr int TN = 8;
constexpr int THREADS_X = BN / TN;                 // 16
constexpr int THREADS_Y = BM / TM;                 // 16
constexpr int NTHREADS = THREADS_X * THREADS_Y;    // 256
// 标量 fallback 用
constexpr int A_PER_THREAD = (BM * BK) / NTHREADS; // 4
constexpr int B_PER_THREAD = (BK * BN) / NTHREADS; // 4
// 向量化后：BM*BK 个 float = BM*BK/4 个 float4，除以线程数
constexpr int A_VEC = (BM * BK / 4) / NTHREADS;    // 1
constexpr int B_VEC = (BK * BN / 4) / NTHREADS;    // 1
}  // namespace

__global__ void sgemm_v6(const float* __restrict__ A,
                         const float* __restrict__ B,
                         float* __restrict__ C,
                         int M, int N, int K) {
    // __align__(16) 是必须的：float4 读写要求 16 B 对齐。
    // 虽然当前尺寸下 SMEM 基址通常已对齐，但显式声明可以避免换尺寸后
    // 出现"有时能跑有时崩"的随机故障。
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

    // 向量化前提：K、N 都是 4 的倍数，任意 (row*K + col) 才能 16 B 对齐。
    // 不满足就整个 kernel 走标量路径（结果正确，只是没有指令数收益）。
    const bool vec_ok = ((K & 3) == 0) && ((N & 3) == 0);

    float a[TM];
    float b[TN];

    for (int t = 0; t < k_tiles; ++t) {
        const int k0 = t * BK;

        if (vec_ok) {
            // ---- A：每线程 1 个 float4（4 个连续 float）----
            // e = tid*4 保证 4 个元素落在同一行内（BK=8 ⇒ c ∈ {0,4}）
            {
                const int e = tid * 4;
                const int r = e / BK;
                const int c = e % BK;
                const int gr = block_row + r;
                if (gr < M && (k0 + c + 3) < K) {
                    *reinterpret_cast<float4*>(&As[r][c]) =
                        *reinterpret_cast<const float4*>(&A[gr * K + k0 + c]);
                } else {
                    // 边界：整个 float4 不在界内时逐元素填（含 0 填充）
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        As[r][c + q] = (gr < M && (k0 + c + q) < K)
                                           ? A[gr * K + k0 + c + q]
                                           : 0.0f;
                    }
                }
            }
            // ---- B：每线程 1 个 float4 ----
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
            // ---- 标量 fallback：与 V5 完全一致 ----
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

        // ---- 计算：a[] 标量（跨行，无法向量化），b[] 两次 LDS.128 ----
        // b[] 的 float4 读只依赖 SMEM 对齐（本版用 __align__(16) 保证了），
        // 与 K/N 是否 4 的倍数无关，所以这里不需要 vec_ok 分支。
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
                             dim3 block(THREADS_X, THREADS_Y);   // (16,16)
                             dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
                             sgemm_v6<<<grid, block>>>(A, B, C, M, N, K);
                         });
}
