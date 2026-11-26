// =============================================================================
// v4_thread_tiling_1d.cu —— V4 一维线程分块（每线程算 4 个元素）
//
// 文件职责
// --------
// 在 V3 的 SMEM tile 基础上，让每个线程沿 N 方向负责 4 个连续输出元素。
// 目的不是减少全局访存（V3 已经降下来了），而是提高寄存器复用：
// 一次 A 的读取可服务 4 次乘加，算术指令占比上升。
//
// 核心改动 vs V3
// --------------
// 每线程维护 float acc[4]，block 内线程数降为原来的 1/4（或 tile 扩大），
// 内层循环从「1 次 load + 1 次 FMA」变成「1 次 load + 4 次 FMA」。
//
// 预期硬件事实
// ------------
// - 寄存器使用量上升，occupancy 可能下降——这是后续版本要盯住的反向指标
// - sm__inst_executed 中 FFMA 占比上升，LSU 压力下降
// - 预期达 cuBLAS 比例：30%–35%（__FILL__）
//
// TODO
// ----
// [ ] 实现 acc[4] 的一维分块（当前为 SKELETON）
// [ ] 用 ncu 的 LaunchStats 记录 registers/thread，与 V3 对比
// [ ] 若 occupancy 明显下降，记录「为什么仍然更快」的一句话解释
//
// 验收标准
// --------
// - error_cnt == 0；gflops 达到 V3 的 1.2 倍以上
// - registers/thread 上升但 < 64（越过 64 会掉到 2 个 block/SM）
// =============================================================================
#include "gemm_harness.h"

// SKELETON: 当前为 V1 逻辑，保证可编译、可对拍、可出数（数字无效，仅验证流水线）
__global__ void sgemm_v4(const float* __restrict__ A,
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
    const int rc = parse_args(argc, argv, o, "v4_thread_tiling_1d");
    if (rc != 0) return rc == 1 ? 0 : rc;

    return run_benchmark("v4_thread_tiling_1d", o,
                         [](const float* A, const float* B, float* C,
                            int M, int N, int K) {
                             dim3 block(16, 16);
                             dim3 grid((N + 15) / 16, (M + 15) / 16);
                             sgemm_v4<<<grid, block>>>(A, B, C, M, N, K);
                         });
}
