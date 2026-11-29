// V8 warp tiling + padding + autotune。当前是骨架，跑的还是 V1 逻辑
// padding 32→33 把 32 路冲突压到 1 路，预期降 15%+（本版未实测）
#include "gemm_harness.h"

// 编译期候选表，host 侧选完再 dispatch，别让运行期分支进 kernel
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

// SKELETON：V1 逻辑，可编译可对拍，数字无效别写进表
// 实现建议 template<int BM,int BN,int BK> 实例化 8 份，host 按 autotune 结果选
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
