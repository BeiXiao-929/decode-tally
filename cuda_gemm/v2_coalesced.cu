// V2 骨架。合并让 warp 沿 N 连续，A 侧就只能广播，两者靠 SMEM 兼得
#include "gemm_harness.h"

// SKELETON：仍是 V1 逻辑，gflops 不能入表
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
