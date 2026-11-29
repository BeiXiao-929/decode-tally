// V3 SMEM tiling。全局读上限 32 倍，实测 1.35× vs V1，差额是同步与 FFMA 开销
#include "gemm_harness.h"

namespace {
// 1024 线程正好铺满 tile，每线程 1 元素；多元素是 V4/V5 的变量
constexpr int BM = 32;
constexpr int BN = 32;
constexpr int BK = 32;
}  // namespace

__global__ void sgemm_v3(const float* __restrict__ A,
                         const float* __restrict__ B,
                         float* __restrict__ C,
                         int M, int N, int K) {
    // 8 KB/block，sm_89 有 100 KB，卡 occupancy 的是寄存器
    // 32 宽无冲突：As 广播、Bs 天然错 bank，padding 是 V8 的事
    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row = blockIdx.y * BM + ty;
    const int col = blockIdx.x * BN + tx;

    float acc = 0.0f;
    const int k_tiles = (K + BK - 1) / BK;

    for (int t = 0; t < k_tiles; ++t) {
        const int k0 = t * BK;

        // 越界填 0，不能 return：syncthreads 要求全 block 到达
        As[ty][tx] = (row < M && (k0 + tx) < K) ? A[row * K + k0 + tx] : 0.0f;
        Bs[ty][tx] = ((k0 + ty) < K && col < N) ? B[(k0 + ty) * N + col] : 0.0f;

        __syncthreads();

        // 全展开挤 I-cache，不展开则在 FFMA 之间插满 LDS 等待
#pragma unroll 8
        for (int k = 0; k < BK; ++k) {
            acc += As[ty][k] * Bs[k][tx];
        }

        __syncthreads();  // 少这条，第 2 轮开始读到被覆盖的 tile
    }

    if (row < M && col < N) {
        C[row * N + col] = acc;
    }
}

int main(int argc, char** argv) {
    GemmOptions o;
    const int rc = parse_args(argc, argv, o, "v3_smem_tiling");
    if (rc != 0) return rc == 1 ? 0 : rc;

    return run_benchmark("v3_smem_tiling", o,
                         [](const float* A, const float* B, float* C,
                            int M, int N, int K) {
                             dim3 block(BN, BM);  // 1024 线程，sm_89 单块上限
                             dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
                             sgemm_v3<<<grid, block>>>(A, B, C, M, N, K);
                         });
}
