// =============================================================================
// v1_naive.cu —— V1 朴素实现（基线中的基线）
//
// 文件职责
// --------
// 每线程计算 C 的一个元素，三重循环直接读全局内存。这是八版蒸进路线的起点，
// 也是后面所有「快了多少」的分母：任何优化都必须相对它报出倍数，而不是相对
// 上一版报百分比（否则历史数据无法纵向比较）。
//
// 核心改动 vs 上一版
// ------------------
// 无（起点）。全局访存完全不合并：warp 内 32 个线程读 B 的同一列，
// 地址跨度 N*4 字节，一个 warp 的一次访存被拆成 32 次 32B 事务，
// 有效带宽利用率预计只有峰值的 1/8 左右。
//
// 预期硬件事实（回填实测后应能在 ncu 里对上）
// ------------------------------------------
// - dram__bytes.sum 远高于理论值 (M*K + K*N + M*N)*4，说明重复搬运
// - l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum / request 约 32（未合并）
// - 预期达 cuBLAS 比例：3%–5%（__FILL__ 待实测）
//
// TODO
// ----
// [ ] 补齐 --flush-l2 支持（当前 harness 未暴露，见 gemm_harness.h TODO）
// [ ] 记录该版本在同一形状下的 ncu SpeedOfLight 两个百分比，写入 results/
//
// 验收标准
// --------
// - M=N=K=512 下 error_max < 1e-3，error_cnt == 0（对拍 CPU double 参考）
// - gflops > 0 且能稳定复现（连跑两次偏差 < 3%）
// - 作为 V2..V8 的 ratio_to_cublas 分母，必须锁频采集后再入表
// =============================================================================
#include "gemm_harness.h"

__global__ void sgemm_v1(const float* __restrict__ A,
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
    const int rc = parse_args(argc, argv, o, "v1_naive");
    if (rc != 0) return rc == 1 ? 0 : rc;

    return run_benchmark("v1_naive", o,
                         [](const float* A, const float* B, float* C,
                            int M, int N, int K) {
                             dim3 block(16, 16);
                             dim3 grid((N + 15) / 16, (M + 15) / 16);
                             sgemm_v1<<<grid, block>>>(A, B, C, M, N, K);
                         });
}
