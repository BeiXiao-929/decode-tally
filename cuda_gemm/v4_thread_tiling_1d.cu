// V4 骨架。1 load 喂 4 FFMA，V4 只为隔离"每线程多元素"这一个变量
#include "gemm_harness.h"

// SKELETON：仍是 V1 逻辑，gflops 不能入表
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
