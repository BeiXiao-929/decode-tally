// =============================================================================
// v5_thread_tiling_2d.cu —— V5 二维线程分块（每线程 8×8）
//
// 文件职责
// --------
// 在 V3 的 block tiling 之上再加一层 thread tiling：每个线程不再只算 1 个 C 元素，
// 而是算 8×8 = 64 个。这是整个八版路线里最关键的一跳——它改变的不是"数据从哪读"，
// 而是"每个 FFMA 需要几个 load"，也就是计算访存比。
//
// 核心改动 vs V3
// --------------
// V3：每线程 1 元素 → 每个 FFMA 要 2 个 SMEM 操作数 → 16 FFMA/cycle 天花板（峰值 12.5%）
// V5：每线程 8×8     → 16 次 SMEM load 服务 64 次 FFMA → 比例 0.5 → 4，压力降 8 倍
//
// 每元素 load 次数（这是 V5 全部收益的来源）
// ----------------------------------------
//              全局           SMEM
// V1/V2        2K             0
// V3           2K/32          2K          ← 只换了介质，次数没降
// V5           2K/32          2K/8        ← 这才是真正的减少
//
// 每 SM 的 FFMA 上限随之从 16/cycle 抬到不再被 LSU 卡住的量级，
// 理论上限从峰值的 12.5% 抬到 80%+。实际能到多少取决于寄存器与 occupancy。
//
// 参数选择与寄存器预算（本版唯一需要精细调的地方）
// ----------------------------------------------
// BM=BN=128, BK=8, TM=TN=8, block=(16,16)=256 线程
//   - SMEM: (128×8 + 8×128)×4B = 8 KB（与 V3 相同，SMEM 不是限制项）
//   - 累加器: 64 个 float → 至少 64 个寄存器
//   - 片段: a[8] + b[8] = 16 个 → 内层循环还要更多
//   - 若超过 168 regs，occupancy 掉到 1 block/SM；超过 255 会 spill
//   → ptxas 的 "Used N registers" 是本版最重要的一个数，比 GFLOPS 先看
//
// 为什么是 8×8，不是 4×4 或 16×16
// -------------------------------
//   4×4 ：8 次 load 服务 16 FFMA，比例 2 → 提升有限（V4 的定位）
//   16×16：256 个累加器 → 必然 spill（255 regs 是硬上限）
//   8×8 是"64 acc + 16 frag + 索引"能塞进 128–168 regs 的最大平方块。
//   这是它的由来，不是随便挑的数字。
//
// Bank conflict（本版故意不解决，留给 V8）
// ----------------------------------------
// warp = 32 线程 = (2 行 ty) × (16 列 tx)
//   As[ty*8+i][k]：地址 (ty*8+i)*8 + k，warp 内 ty 只有 0/1 两个值，步长 64 → 同 bank
//                  ⇒ 2-way conflict（只有 2 个不同地址，不严重）
//   Bs[k][tx*8+j]：地址 k*128 + tx*8 + j，tx 步长 8，16 个 tx 映射到 4 个 bank
//                  ⇒ 4-way conflict（这个更痛）
// 解法是 padding（Bs[8][132]）或 swizzle，属 V8 范围。V5 保持原样，
// 这样 V5→V8 的提升才有干净归因：**同一份 thread tiling，只加 padding。**
//
// 512³ 上 block 数不足（已知局限，非 bug）
// --------------------------------------
// 128×128 的 block 算 512³ 只有 (4×4)=16 个 block，而卡上有 24 个 SM →
// 8 个 SM 闲置，且只有 1 波（无尾波可掩盖）。所以 512³ 的 V5 会明显低于
// 1024³/2048³。这不是实现错，是 tile 尺寸与小矩阵不匹配；要么换小 tile，
// 要么就看 1024 以上的数据。报告里必须写清，否则 512 那格会被误读成"没优化好"。
//
// TODO
// ----
// [x] 实现 8×8 thread tiling，累加器常驻寄存器
// [x] 边界用 0 填充，同步点前不 return
// [ ] 记录实际 registers 与 occupancy（ptxas 输出 + 按 regs 推算）
// [ ] 若 ptxas 报 spill，降到 4×4 或把 BK 从 8 降到 4 再试（保留对照数据）
// [ ] 试 BM=BN=64（512³ 的 block 数从 16 变 64，看小尺寸是否反超）
//
// 验收标准
// --------
// - error_cnt == 0（512³ 全量对拍）
// - GFLOPS@2048 达到 V3 的 2 倍以上（V3 = 1030 ⇒ 目标 > 2060）
// - ptxas 无 spill；若 spill，记录降级方案的实际数字，不要只报最好的那组
// =============================================================================
#include "gemm_harness.h"

namespace {
constexpr int BM = 128;   // block 覆盖的 C 行数
constexpr int BN = 128;   // block 覆盖的 C 列数
constexpr int BK = 8;     // 沿 K 的步长
constexpr int TM = 8;     // 每线程算 TM 行
constexpr int TN = 8;     // 每线程算 TN 列
constexpr int THREADS_X = BN / TN;                 // 16
constexpr int THREADS_Y = BM / TM;                 // 16
constexpr int NTHREADS = THREADS_X * THREADS_Y;    // 256
constexpr int A_ELEMS = BM * BK;                   // 1024
constexpr int B_ELEMS = BK * BN;                   // 1024
constexpr int A_PER_THREAD = A_ELEMS / NTHREADS;   // 4
constexpr int B_PER_THREAD = B_ELEMS / NTHREADS;   // 4
}  // namespace

__global__ void sgemm_v5(const float* __restrict__ A,
                         const float* __restrict__ B,
                         float* __restrict__ C,
                         int M, int N, int K) {
    // 8 KB / block：As 4 KB + Bs 4 KB。sm_89 有 100 KB，可放 12 个，
    // 所以限制 occupancy 的是寄存器而不是 SMEM。
    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];

    const int tx = threadIdx.x;   // 0..15，对应 C 的列方向
    const int ty = threadIdx.y;   // 0..15，对应 C 的行方向
    const int tid = ty * THREADS_X + tx;

    // 本线程负责的 C 子块左上角（全局坐标）
    const int c_row = blockIdx.y * BM + ty * TM;
    const int c_col = blockIdx.x * BN + tx * TN;

    // 64 个累加器常驻寄存器。必须零初始化：K 方向的 tile 是累加的。
    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;

    const int k_tiles = (K + BK - 1) / BK;

    for (int t = 0; t < k_tiles; ++t) {
        const int k0 = t * BK;

        // ---- 载入 A 的 128×8 tile：256 线程各填 4 个元素 ----
        // tid 连续铺开 → warp 内 c 连续 8 个 float，部分合并。
        // 完全合并要改成「按列优先 + float4」，那是 V6 的事。
#pragma unroll
        for (int i = 0; i < A_PER_THREAD; ++i) {
            const int idx = tid + i * NTHREADS;
            const int r = idx / BK;
            const int c = idx % BK;
            const int gr = blockIdx.y * BM + r;
            As[r][c] = (gr < M && (k0 + c) < K) ? A[gr * K + k0 + c] : 0.0f;
        }

        // ---- 载入 B 的 8×128 tile ----
        // warp 内 c 连续 32 个 float → 完美合并（128 B 一个事务）。
#pragma unroll
        for (int i = 0; i < B_PER_THREAD; ++i) {
            const int idx = tid + i * NTHREADS;
            const int r = idx / BN;
            const int c = idx % BN;
            const int gc = blockIdx.x * BN + c;
            Bs[r][c] = ((k0 + r) < K && gc < N) ? B[(k0 + r) * N + gc] : 0.0f;
        }

        __syncthreads();  // 写后读：等整个 tile 就位

        // ---- 核心：每个 k 取 8 个 A、8 个 B，做 64 次 FFMA ----
        // 16 次 SMEM load : 64 次 FFMA = 1:4。V3 是 2:1。这就是全部差别。
        //
        // a[] / b[] 声明在 k 循环**外面**：如果写在 unroll 的循环体里，
        // 编译器会给每个展开后的迭代各分配一套寄存器（8 份 × 16 = 128 个），
        // 64 个累加器再加 128 个片段必然 spill。放在外面就只复用同一套。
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

        __syncthreads();  // 读后写：本轮算完才能覆盖 tile
    }

    // ---- 写回：只有这里判边界 ----
    // 提前 return 会破坏 __syncthreads 的到达一致性（同 V3 的坑）。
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
                             dim3 block(THREADS_X, THREADS_Y);   // (16,16) = 256
                             dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
                             sgemm_v5<<<grid, block>>>(A, B, C, M, N, K);
                         });
}
