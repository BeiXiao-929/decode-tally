// =============================================================================
// cublas_ref.cu —— cuBLAS 基线（对照组，必须开源）
//
// 文件职责
// --------
// 为八个版本提供同卡、同形状、同精度、同测量方式的 cuBLAS 基线。
// 没有它，所有「达到 cuBLAS 的 XX%」都是空话；而基线实现方式一旦不同
// （例如不用 column-major、用了 batched、开了 TF32），比例就失去意义。
//
// 为什么不用 torch.matmul 当基线
// ------------------------------
// torch 会引入 dispatch 与可能的 TF32 默认开启（torch 2.x 对 matmul 有
// allow_tf32 设置），与纯 FP32 的 cublasSgemm 不同口径。收益对比必须
// 同精度，所以这里直接调 cublasSgemm，并在输出里声明 CUBLAS_COMPUTE_32F。
//
// 注意：cuBLAS 是 column-major。为了与 row-major 的 A[M,K] x B[K,N] 对齐，
// 用恒等式 C^T = B^T A^T，即调用 cublasSgemm(N, N, N, M, K, ...) 传 B/A。
// 这一行如果写错，比例会凭空差 3 倍，是本文件最容易出错的地方。
//
// TODO
// ----
// [ ] 增加 CUBLAS_TF32_TENSOR_OP_MATH 对照（标注为「不同精度」，不与 FP32 版本混比）
// [ ] 增加 cublasLt + heuristic 版本，作为「理论可达上界」的参考点
//
// 验收标准
// --------
// - 同一形状下本程序与 torch.matmul（TF32 关闭）的 GFLOPS 差异 < 10%
// - RESULT 行中 version 字段为 "cublas"，供 benchmark.py 直接做比值分母
// - 不在此程序内做任何误差校验（cuBLAS 结果作为参考值本身）
// =============================================================================
#include <cublas_v2.h>

#include "gemm_harness.h"

int main(int argc, char** argv) {
    GemmOptions o;
    const int rc = parse_args(argc, argv, o, "cublas");
    if (rc != 0) return rc == 1 ? 0 : rc;

    cublasHandle_t handle;
    if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "cublasCreate failed\n");
        return 3;
    }
    // 明确 FP32 计算，不启用 TF32，保证与其他八版同口径
    cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH);

    return run_benchmark("cublas", o,
                         [&handle](const float* A, const float* B, float* C,
                                   int M, int N, int K) {
                             const float alpha = 1.0f, beta = 0.0f;
                             // row-major C[M,N] = A[M,K] * B[K,N]
                             // 等价于 column-major C^T[N,M] = B^T[N,K] * A^T[K,M]
                             cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                         N, M, K, &alpha, B, N, A, K, &beta,
                                         C, N);
                         });
}
