// =============================================================================
// v2_coalesced.cu —— V2 全局内存合并访存
//
// 文件职责
// --------
// 只改一件事：让同一个 warp 的 32 个线程访问连续的全局地址。
// 做法是把「线程索引 -> (row, col)」的映射改成 warp 内线程沿 N 维连续，
// 并让 A 的访问沿 K 维连续（两者不可能同时最优，V3 用 SMEM 解决这个矛盾）。
//
// 核心改动 vs V1
// --------------
// C 的写入与 B 的读取改为列方向连续（coalesced），A 的读取广播到 warp。
// 单次访存从 32 次 32B 事务合并为 1 次 128B 事务。
//
// 预期硬件事实
// ------------
// - sectors/request 从 ~32 降到 ~4（128B = 4 个 sector）
// - dram 有效带宽上升，但总访存量仍远高于理论值（没有复用）
// - 预期达 cuBLAS 比例：8%–12%（__FILL__）
//
// TODO
// ----
// [ ] 实现合并索引（当前 kernel body 仍为 V1 逻辑，属 SKELETON）
// [ ] 用 ncu 的 l1tex sectors/request 对比 V1，把两个数字写进 results/
// [ ] 注意 bank conflict 与合并是两件事：本版只看全局访存，不涉及 SMEM
//
// 验收标准
// --------
// - error_cnt == 0；gflops > V1 的 1.5 倍（合并带来的是量级改善，不该只有几个点）
// - ncu 中 l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum 相对 V1 下降 5 倍以上
// =============================================================================
#include "gemm_harness.h"

// SKELETON: 当前为 V1 逻辑，保证可编译、可对拍、可出数（数字无效，仅验证流水线）
__global__ void sgemm_v2(const float* __restrict__ A,
                         const float* __restrict__ B,
                         float* __restrict__ C,
                         int M, int N, int K) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;

    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        acc += A[row * K + k] * B[k * N + col];
    }
    C[row * N + col] = acc;
}

int main(int argc, char** argv) {
    GemmOptions o;
    const int rc = parse_args(argc, argv, o, "v2_coalesced");
    if (rc != 0) return rc == 1 ? 0 : rc;

    return run_benchmark("v2_coalesced", o,
                         [](const float* A, const float* B, float* C,
                            int M, int N, int K) {
                             dim3 block(16, 16);
                             dim3 grid((N + 15) / 16, (M + 15) / 16);
                             sgemm_v2<<<grid, block>>>(A, B, C, M, N, K);
                         });
}
