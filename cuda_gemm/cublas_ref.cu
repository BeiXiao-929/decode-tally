// cuBLAS 基线。不用 torch.matmul：TF32 默认开，口径不同，比例全废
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
    // 锁 FP32，别让 TF32 混进来
    cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH);

    return run_benchmark("cublas", o,
                         [&handle](const float* A, const float* B, float* C,
                                   int M, int N, int K) {
                             const float alpha = 1.0f, beta = 0.0f;
                             // cuBLAS 是 column-major，借 C^T = B^T A^T 传参
                             // M/N 传反比例会差 3 倍，改这行先跑 512³ 对拍
                             cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                         N, M, K, &alpha, B, N, A, K, &beta,
                                         C, N);
                         });
}
