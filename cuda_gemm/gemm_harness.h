// SGEMM 统一夹具，八版共用，改这里等于改所有版本的横比口径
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
    double warmup_ms = 1000.0;
    bool check = true;
};

// double 累加，别把参考解的舍入误差算到 kernel 头上
// rows 是采样行数，全量校验时传 M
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
    std::mt19937 rng(1234);  // 固定种子，对拍和跨版本比较都要同一输入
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

    // 预热按次数 + 墙钟双门槛。固定 20 次在 512³ 只有 8 ms、4096³ 是 3.2 s，
    // 两者进计时时的 boost 状态不同，实测 512³ 被低估约 30%
    const auto t_warm0 = std::chrono::steady_clock::now();
    int w = 0;
    do {
        launch(dA, dB, dC, o.M, o.N, o.K);
        CUDA_CHECK(cudaDeviceSynchronize());  // 预热期同步，墙钟才反映真实进度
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
    // 必须 long long：2048³ = 2^33、4096³ = 2^36 在 int32 下正好溢出成 0，
    // 大矩阵会被判成小矩阵，然后跑几小时 CPU 参考解（踩过）
    const long long mnk = static_cast<long long>(o.M) * o.N * o.K;
    const long long kFullCheckMax = 200000000LL;  // 2e8 次乘加，CPU double 约 0.3 s
    const int kSampledRows = 32;                  // 4096³ 采样 32 行约 5 s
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
    const double gbytes = bytes / (median * 1e-3) / 1e9;  // 理论上界，Roofline 点用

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
