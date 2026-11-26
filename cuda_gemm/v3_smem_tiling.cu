// =============================================================================
// v3_smem_tiling.cu —— V3 共享内存分块（block tiling）
//
// 文件职责
// --------
// 把 A、B 的 tile 搬到 SMEM，块内 1024 个线程共享同一批数据，把全局访存量
// 从「每线程 K 次读」降到「每块 K/BK 次读」。这是 SGEMM 从「访存受限」
// 转向「计算受限」的分水岭，也是八版里收益最大的一跳。
//
// 核心改动 vs V2
// --------------
// 双层循环：外层沿 K 以 BK 步进，内层先把 A_tile[BM][BK] 与 B_tile[BK][BN]
// 载入 SMEM，__syncthreads() 后每个线程在 SMEM 上做 BK 次乘加。
//
// 全局 load 次数（这是本版唯一要算清的事）
// ----------------------------------------
// V1/V2：每个 C 元素读 2K 个 float          → M·N·2K
// V3   ：每个 block 读 (BM·BK + BK·BN)·(K/BK) = 2·BM·BK·(K/BK)
//        block 数 (M/BM)·(N/BN)
//        合计 M·N·K·2/BN（BM=BN 时）        → 降低 BN 倍 = 32 倍
//
// 32 倍是理论上限，不可能全拿到：V1 已跑到峰值 8%，×32 会超过 100%，
// 所以瓶颈必然转移到别处（FFMA 吞吐、SMEM 带宽、同步开销）。
// 预期落在 20%–25% 峰值，对应相对 V1 的 2.5–3 倍——上限 32 倍、实际 3 倍，
// 差额就是本版新引入的成本，后面每一版都在消它。
//
// 为什么 32 宽不 padding 也不 bank conflict
// ----------------------------------------
// 容易误判。逐个访问模式看（warp = 32 个连续 tx，ty 固定）：
//   As[ty][k]：warp 内 ty 与 k 都固定 → 32 个线程读同一个 float → 广播，无冲突
//   Bs[k][tx]：tx 连续 0..31 → 落在 32 个不同 bank → 无冲突
// 所以本版 smem 是「无冲突」的，V8 的 padding 解决的是**另一个问题**：
// 当每线程算多个元素、访问 As[k][ty] 这类转置模式时才会撞 bank。
// 报告里必须把「全局合并」与「SMEM 冲突」分成两件事说，否则 V8 的收益来源讲不清。
//
// 两个容易写错的点
// ----------------
// 1) 不能在 kernel 开头 `if (row >= M || col >= N) return;`
//    __syncthreads() 要求 block 内所有线程都到达。提前 return 会让部分线程
//    缺席同步点，行为未定义（常见表现是随机挂死或结果错乱）。
//    正确做法：load 阶段越界填 0，只有最后写回时才判断边界。
// 2) 两次 __syncthreads() 缺一不可
//    写后读前（保证 tile 载完）＋ 读后写前（保证本轮乘加读完再覆盖）。
//    只留第一个会在第 2 轮开始读到被覆盖的数据。
//
// 预期硬件事实
// ------------
// - dram__bytes_read.sum 相对 V2 下降接近 32 倍（若无此数，用 gflops 反推）
// - 瓶颈从 dram 转到 ffma 与 smem：sm__pipe_fma_cycles_active 上升
// - mio_throttle / short_scoreboard 可能上升，属预期（同步与 smem 压力）
// - occupancy 受限：1024 线程 + ~40 regs → 每 SM 仅 1 个 block（50%）
//   这是 V5「每线程多元素」要解决的下一个问题，不是本版的缺陷
//
// TODO
// ----
// [x] 实现 SMEM tiling（BM=BN=BK=32）
// [x] 边界用 0 填充，避免 __syncthreads 前 return
// [x] 记录 32 倍理论上限与 3 倍实际收益的差额来源
// [ ] 在 ncu Memory Workload 面板确认全局读字节下降倍数（本机无计数器，待云卡）
// [ ] 试 BM=BN=16 / 64 两档，确认 32 是这颗 24 SM 卡上的最优点
//
// 验收标准
// --------
// - error_cnt == 0（512³ 走全量 CPU double 对拍），error_max < 1e-3
// - gflops 达到 V1 的 2.5 倍以上（本机 V1 = 900 GFLOPS 量级）
// - 跨轮复现偏差 < 5%（用 --repeats 3 取最快，与 V1 同协议）
// =============================================================================
#include "gemm_harness.h"

namespace {
// 32×32×32 的理由：block 内 1024 线程正好铺满一个 tile，每线程算 1 个 C 元素，
// 不多不少——引入「每线程多元素」就变成 V4/V5 的内容，V3 要保证只有 tiling 一个变量。
constexpr int BM = 32;
constexpr int BN = 32;
constexpr int BK = 32;
}  // namespace

__global__ void sgemm_v3(const float* __restrict__ A,
                         const float* __restrict__ B,
                         float* __restrict__ C,
                         int M, int N, int K) {
    // 2 × 32 × 32 × 4B = 8 KB / block。sm_89 有 100 KB SMEM/SM，
    // 所以 SMEM 不是本版的 occupancy 限制因素，寄存器才是。
    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];

    const int tx = threadIdx.x;   // 0..31，对应 C 的列方向
    const int ty = threadIdx.y;   // 0..31，对应 C 的行方向
    const int row = blockIdx.y * BM + ty;
    const int col = blockIdx.x * BN + tx;

    float acc = 0.0f;
    const int k_tiles = (K + BK - 1) / BK;

    for (int t = 0; t < k_tiles; ++t) {
        const int k0 = t * BK;

        // 载入 A_tile：线程 (ty,tx) 取 A[row][k0+tx]
        // 同一 warp 内 tx 连续 → 全局地址连续 → 合并访存（这是相对 V2 的实质改善）
        // 越界填 0：保证同步点全员到达，且 0 参与乘加不影响结果
        As[ty][tx] = (row < M && (k0 + tx) < K) ? A[row * K + k0 + tx] : 0.0f;

        // 载入 B_tile：线程 (ty,tx) 取 B[k0+ty][col]
        // 同一 warp 内 tx 连续 → B 的行内连续 → 同样合并
        Bs[ty][tx] = ((k0 + ty) < K && col < N) ? B[(k0 + ty) * N + col] : 0.0f;

        __syncthreads();  // 写后读：等整个 tile 就位

        // SMEM 上做 BK 次乘加。展开 8 是折中：全展开(32) 会拉长指令序列、
        // 挤占 I-cache；不展开则 FFMA 之间插满 smem load 的等待。
#pragma unroll 8
        for (int k = 0; k < BK; ++k) {
            acc += As[ty][k] * Bs[k][tx];
        }

        __syncthreads();  // 读后写：本轮算完才能覆盖 tile
    }

    // 只有这里判断边界。提前 return 会破坏 __syncthreads 的到达一致性。
    if (row < M && col < N) {
        C[row * N + col] = acc;
    }
}

int main(int argc, char** argv) {
    GemmOptions o;
    const int rc = parse_args(argc, argv, o, "v3_smem_tiling");
    if (rc != 0) return rc == 1 ? 0 : rc;

    return run_benchmark("v3_smem_tiling", o,
                         [](const float* A, const float* B, float* C,
                            int M, int N, int K) {
                             // block = (BN, BM) = 1024 线程，是 sm_89 的单块上限；
                             // 每线程 1 个 C 元素，与 V1 的「每线程 1 元素」可比，
                             // 这样两版的差异只来自 tiling。
                             dim3 block(BN, BM);
                             dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
                             sgemm_v3<<<grid, block>>>(A, B, C, M, N, K);
                         });
}
