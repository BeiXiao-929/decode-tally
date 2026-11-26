// =============================================================================
// gemm_harness.h —— SGEMM 统一测量夹具
//
// 文件职责
// --------
// 1. 提供唯一的计时/校验入口 run_benchmark()，八个版本共用，保证横向可比：
//    warmup 20 轮 -> 每轮 CUDA Event 打点 -> 100 轮取中位数 -> 前后 synchronize
// 2. 提供 CPU double 参考实现 cpu_gemm_ref()，三级校验策略：
//    M*N*K <= 2e8   → full   ：全量校验（512^3 约 0.3 s）
//    M*N*K >  2e8   → sampled：只校验前 32 行（4096^3 约 5 s，够发现寻址/边界错误）
//    --no-check     → none   ：不校验
//    注意：阈值用 long long 计算。int32 下 2048^3、4096^3 都恰好溢出成 0，
//    会让大尺寸误判为"小矩阵"从而跑几小时 CPU 参考解（已实测踩到）。
// 3. 统一输出一行 `RESULT {json}`，由 benchmark.py 解析；人肉跑也能直接看懂
//
// TODO
// ----
// [ ] 增加 --flush-l2 开关（评价访存受限版本时需要，大 GEMM 默认可关）
// [ ] 增加 cuBLASLt 的 epilogue/启发式对照（当前只对照 cublasSgemm）
//
// 验收标准
// --------
// - 任何版本编出来的可执行文件，在 M=N=K=512 下 RESULT 行 error_max < 1e-3
// - 同一可执行文件连跑两次，gflops 相对偏差 < 3%（锁频后）
// - 参数非法（如 M<=0）时 exit 2 并打印用法，不允许静默返回 0
// =============================================================================
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CUDA_CHECK(expr)                                                     \
    do {                                                                     \
        cudaError_t _e = (expr);                                             \
        if (_e != cudaSuccess) {                                             \
            std::fprintf(stderr, "[CUDA ERROR] %s @ %s:%d -> %s\n", #expr,    \
                         __FILE__, __LINE__, cudaGetErrorString(_e));        \
            std::exit(3);                                                    \
        }                                                                    \
    } while (0)

struct GemmOptions {
    int M = 512;
    int N = 512;
    int K = 512;
    int warmup = 20;
    int iters = 100;
    double warmup_ms = 1000.0;  // 时间基预热下限，见 run_benchmark 内注释
    bool check = true;
};

// CPU 参考：double 累加，避免把参考实现的舍入误差算到 kernel 头上。
// rows 表示只算前 rows 行（采样校验用）；全量校验时传 M。
inline void cpu_gemm_ref(const float* A, const float* B, float* C,
                         int rows, int N, int K) {
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < N; ++j) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<double>(A[i * K + k]) *
                       static_cast<double>(B[k * N + j]);
            }
            C[i * N + j] = static_cast<float>(acc);
        }
    }
}

inline void print_usage(const char* prog, const char* version) {
    std::printf(
        "usage: %s [M N K] [--warmup N] [--warmup-ms MS] [--iters N] [--no-check]\n"
        "  version: %s\n"
        "  default: 512 512 512 --warmup 20 --warmup-ms 1000 --iters 100\n"
        "  --warmup-ms: 墙钟预热下限（毫秒），保证各尺寸进入计时时 GPU 时钟状态一致\n",
        prog, version);
}

inline int parse_args(int argc, char** argv, GemmOptions& o,
                      const char* version) {
    int pos = 0;
    int nums[3] = {0, 0, 0};
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--warmup" && i + 1 < argc) {
            o.warmup = std::atoi(argv[++i]);
        } else if (a == "--iters" && i + 1 < argc) {
            o.iters = std::atoi(argv[++i]);
        } else if (a == "--warmup-ms" && i + 1 < argc) {
            o.warmup_ms = std::atof(argv[++i]);
        } else if (a == "--no-check") {
            o.check = false;
        } else if (a == "-h" || a == "--help") {
            print_usage(argv[0], version);
            return 1;
        } else {
            if (pos >= 3) {
                print_usage(argv[0], version);
                return 2;
            }
            nums[pos++] = std::atoi(a.c_str());
        }
    }
    if (pos >= 1) o.M = nums[0];
    if (pos >= 2) o.N = nums[1];
    if (pos >= 3) o.K = nums[2];
    if (o.M <= 0 || o.N <= 0 || o.K <= 0 || o.warmup < 0 || o.iters <= 0) {
        print_usage(argv[0], version);
        return 2;
    }
    return 0;
}

template <typename Launch>
inline int run_benchmark(const char* version, const GemmOptions& o, Launch launch) {
    const size_t nA = static_cast<size_t>(o.M) * o.K;
    const size_t nB = static_cast<size_t>(o.K) * o.N;
    const size_t nC = static_cast<size_t>(o.M) * o.N;
    const size_t bytes = (nA + nB + nC) * sizeof(float);

    std::vector<float> hA(nA), hB(nB), hC(nC, 0.0f);
    std::mt19937 rng(1234);  // 固定种子：对拍与跨版本比较都要同一输入
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (auto& v : hA) v = dist(rng);
    for (auto& v : hB) v = dist(rng);

    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, nA * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB, nB * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC, nC * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dA, hA.data(), nA * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), nB * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dC, 0, nC * sizeof(float)));

    // 预热：次数 + 墙钟双门槛。
    // 固定 20 次迭代在 512^3 上只有 ~8 ms、4096^3 上是 ~3.2 s，两者进入计时时的
    // GPU 时钟状态完全不同（笔记本 GPU 的 boost 是随负载爬坡的），实测会让 512^3
    // 系统性低估约 30%。按墙钟预热把各尺寸拉到同一时钟状态，代价是每个 case 多 1 s。
    const auto t_warm0 = std::chrono::steady_clock::now();
    int w = 0;
    do {
        launch(dA, dB, dC, o.M, o.N, o.K);
        CUDA_CHECK(cudaDeviceSynchronize());  // 预热阶段同步，保证墙钟反映真实进度
        ++w;
    } while (w < o.warmup ||
             std::chrono::duration<double, std::milli>(
                 std::chrono::steady_clock::now() - t_warm0).count() < o.warmup_ms);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<cudaEvent_t> starts(o.iters), ends(o.iters);
    for (int i = 0; i < o.iters; ++i) {
        CUDA_CHECK(cudaEventCreate(&starts[i]));
        CUDA_CHECK(cudaEventCreate(&ends[i]));
    }
    for (int i = 0; i < o.iters; ++i) {
        CUDA_CHECK(cudaEventRecord(starts[i]));
        launch(dA, dB, dC, o.M, o.N, o.K);
        CUDA_CHECK(cudaEventRecord(ends[i]));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> ms;
    ms.reserve(o.iters);
    for (int i = 0; i < o.iters; ++i) {
        float t = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&t, starts[i], ends[i]));
        ms.push_back(t);
        cudaEventDestroy(starts[i]);
        cudaEventDestroy(ends[i]);
    }
    std::sort(ms.begin(), ms.end());
    const double median = ms[ms.size() / 2];
    const double p10 = ms[static_cast<size_t>(0.10 * (ms.size() - 1))];
    const double p90 = ms[static_cast<size_t>(0.90 * (ms.size() - 1))];

    double error_max = -1.0;
    int error_cnt = -1;
    // 三级校验。关键：用 long long 算 M*N*K —— int32 下 2048^3 = 2^33、4096^3 = 2^36
    // 都恰好溢出为 0，会让"大矩阵"通过"小矩阵"的阈值判断，进而跑几小时 CPU 参考解。
    const long long mnk = static_cast<long long>(o.M) * o.N * o.K;
    const long long kFullCheckMax = 200000000LL;  // 2e8 次乘加，CPU double 约 0.3 s
    const int kSampledRows = 32;                  // 采样校验行数，4096^3 约 5 s
    const char* check_mode = "none";
    int check_rows = 0;
    if (o.check) {
        if (mnk <= kFullCheckMax) {
            check_mode = "full";
            check_rows = o.M;
        } else {
            check_mode = "sampled";
            check_rows = std::min(o.M, kSampledRows);
        }
    }
    if (check_rows < o.M) {
        std::fprintf(stderr,
                     "[info] 校验模式 %s：只校验前 %d/%d 行（M*N*K = %.3e）\n",
                     check_mode, check_rows, o.M, static_cast<double>(mnk));
    }
    if (check_rows > 0) {
        CUDA_CHECK(cudaMemcpy(hC.data(), dC, nC * sizeof(float), cudaMemcpyDeviceToHost));
        const size_t nRef = static_cast<size_t>(check_rows) * o.N;
        std::vector<float> ref(nRef);
        cpu_gemm_ref(hA.data(), hB.data(), ref.data(), check_rows, o.N, o.K);
        error_max = 0.0;
        error_cnt = 0;
        for (size_t i = 0; i < nRef; ++i) {
            double e = std::fabs(static_cast<double>(hC[i]) - ref[i]);
            error_max = std::max(error_max, e);
            if (e > 1e-3) ++error_cnt;
        }
    }

    const double flops = 2.0 * o.M * o.N * o.K;
    const double gflops = flops / (median * 1e-3) / 1e9;
    const double gbytes = bytes / (median * 1e-3) / 1e9;  // 理论上界，用于 Roofline 点

    std::printf(
        "RESULT {\"version\": \"%s\", \"M\": %d, \"N\": %d, \"K\": %d, "
        "\"median_ms\": %.6f, \"p10_ms\": %.6f, \"p90_ms\": %.6f, "
        "\"gflops\": %.3f, \"gbytes\": %.3f, \"error_max\": %.3e, "
        "\"error_cnt\": %d, \"check_mode\": \"%s\", \"check_rows\": %d, "
        "\"iters\": %d, \"warmup\": %d, \"warmup_ms\": %.0f, \"warmup_actual\": %d}\n",
        version, o.M, o.N, o.K, median, p10, p90, gflops, gbytes, error_max,
        error_cnt, check_mode, check_rows, o.iters, o.warmup, o.warmup_ms, w);
    std::fflush(stdout);

    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
    return (error_cnt > 0) ? 4 : 0;
}
