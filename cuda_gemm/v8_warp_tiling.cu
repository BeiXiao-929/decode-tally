// =============================================================================
// v8_warp_tiling.cu —— V8 Warp tiling + SMEM padding + autotune
//
// 文件职责
// --------
// 本版是八版路线的终点，目标是逼近 cuBLAS 的 60%–75%。三件事：
//   1. Warp tiling：block tile 再切给 8 个 warp，warp 内数据留在寄存器不复用
//   2. SMEM padding：把 tile 宽度从 32 改成 33（或 132），消除 bank conflict
//   3. 形状 autotune：在若干 (BM,BN,BK,TM,TN) 组合里按实测选最优，结果缓存
//
// 为什么 padding 值得单列一条
// --------------------------
// 当线程访问的 SMEM 地址步长恰好是 32 的倍数时，同一 bank 被多个线程命中，
// 一次访问被拆成多次。加一列 padding 把 32 路冲突降到 1 路，在 ncu 里表现为
// bank conflict 计数从百万级掉到接近零，kernel 时间可降 15% 以上。
// 这是本章最值得写进简历的一个细节，也是唯一能用「改一个数字」验证的硬件事实。
//
// 预期硬件事实
// ------------
// - l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum 相对 V7 下降 2 个数量级
// - 不同形状的最优 tile 不同：M=512 与 M=2048 的最佳 BK 可能不一样
// - 预期达 cuBLAS 比例：65%–75%（__FILL__）
//
// TODO
// ----
// [ ] 实现 warp tiling + SMEM padding（当前为 SKELETON）
// [ ] autotune 表：至少覆盖 4 组 (BM,BN,BK)，用 cudaEvent 现场选优并打印选择结果
// [ ] 把 autotune 结果写进 results/cuda_gemm_autotune_*.csv，并在 README 里给出形状->配置表
// [ ] 记录「最优配置随形状变化」的证据，否则无法回答「为什么不做成固定参数」
//
// 验收标准
// --------
// - error_cnt == 0
// - ratio_to_cublas >= 0.60（README 门面指标；这是唯一允许写进简历的比例）
// - bank conflict 计数相对 V7 下降 100 倍以上
// - autotune 在 8 个候选内 3 秒内完成（否则预热成本会吃掉端到端收益）
// =============================================================================
#include "gemm_harness.h"

// autotune 候选表：编译期常量，运行时按实测耗时选择（TODO: 实现选择逻辑）
struct TileConfig {
    int BM;
    int BN;
    int BK;
};

__constant__ TileConfig kCandidates[] = {
    {128, 128, 16}, {128, 128, 32}, {128, 64, 32}, {64, 128, 32},
    {128, 64, 64},   {64, 64, 64},  {256, 128, 32}, {128, 256, 32},
};
constexpr int kNumCandidates = sizeof(kCandidates) / sizeof(TileConfig);

// SKELETON: 当前为 V1 逻辑，保证可编译、可对拍、可出数（数字无效，仅验证流水线）
// 实现时建议用 template<int BM, int BN, int BK> 实例化 8 份 kernel，
// 再由 host 侧按 autotune 结果 dispatch，避免运行期分支进内核。
__global__ void sgemm_v8(const float* __restrict__ A,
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
    const int rc = parse_args(argc, argv, o, "v8_warp_tiling");
    if (rc != 0) return rc == 1 ? 0 : rc;

    return run_benchmark("v8_warp_tiling", o,
                         [](const float* A, const float* B, float* C,
                            int M, int N, int K) {
                             dim3 block(16, 16);
                             dim3 grid((N + 15) / 16, (M + 15) / 16);
                             sgemm_v8<<<grid, block>>>(A, B, C, M, N, K);
                         });
}
