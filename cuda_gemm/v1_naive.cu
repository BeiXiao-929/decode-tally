// V1 基线。八版的倍数分母，别拿上一版当分母
#include "gemm_harness.h"

__global__ void sgemm_v1(const float* __restrict__ A,
                         const float* __restrict__ B,
                         float* __restrict__ C,
                         int M, int N, int K) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;

    float acc = 0.0f;
    // B 走列方向：warp 摊成 32 次 32B 事务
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
