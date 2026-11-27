# profiling —— 归因（把「快了多少」变成「为什么快」）

## 定位

这一层的产出不是代码收益，而是**因果解释**。没有它，前面所有百分比都只是
「我的实现比我的基线快」，面试时一问物理原因就崩。

两个工具分工明确：

| 工具 | 回答 | 输入 | 输出 |
|---|---|---|---|
| `nsys_breakdown.py` | 哪里慢（时间轴上谁占了时间） | `nsys stats` CSV | 类别占比表、kernel 数、空闲率 |
| `ncu_analysis.py` | 为什么慢（硬件计数器归因） | `ncu --csv` | 6 指标对比 + 物理判读 |
| `attribution_report.md` | 合起来怎么讲 | 前两者 + 压测 CSV | 可复现的归因报告 |

## 采集命令（照抄即可）

```bash
mkdir -p profiling/raw      # 已被 .gitignore 忽略

# --- nsys：只在 decode 段采集，避免把权重加载也算进来 ---
nsys profile -o profiling/raw/decode -t cuda,nvtx --capture-range=cudaProfilerApi \
    python -m benchmarks.baseline_matrix --model $MODEL_PATH --batches 1
nsys stats --report cuda_gpu_kern_sum --format csv profiling/raw/decode.nsys-rep \
    > profiling/raw/kern_sum.csv
nsys stats --report cuda_gpu_trace --format csv profiling/raw/decode.nsys-rep \
    > profiling/raw/gpu_trace.csv

# --- 拆解 ---
python -m profiling.nsys_breakdown --stats-csv profiling/raw/kern_sum.csv \
    --trace-csv profiling/raw/gpu_trace.csv

# --- WSL2 替代路径（CUPTI 不上报 kernel 活动时，用 cuda_api_sum 做发射对比）---
nsys stats --report cuda_api_sum --format csv profiling/raw/decode.nsys-rep \
    > profiling/raw/api_sum.csv
python -m profiling.nsys_breakdown --api-csv profiling/raw/api_sum.csv --tokens 128
# 单请求 vs 连续批处理（或基线 vs 融合）对比：
python -m profiling.nsys_breakdown --api-csv profiling/raw/single_api.csv \
    --compare-api profiling/raw/cb_api.csv --base-label single --target-label cb

# --- ncu：定向采集（版本见 cuda_gemm/ncu_collect.sh）---
bash cuda_gemm/ncu_collect.sh --versions v5_thread_tiling_2d,v8_warp_tiling
python -m profiling.ncu_analysis --baseline profiling/raw/ncu_v5_thread_tiling_2d.csv \
    --fused profiling/raw/ncu_v8_warp_tiling.csv

# --- 没有采集也能验证解析逻辑 ---
python -m profiling.nsys_breakdown --demo
python -m profiling.nsys_breakdown --demo-api
python -m profiling.ncu_analysis --demo
```

## 五个指标的判读规则（这是本目录的核心内容）

| 面板 | 指标 | 判读 |
|---|---|---|
| SpeedOfLight | SM 吞吐、DRAM 吞吐 | 两者都 < 60% → 延迟/占用率问题，不是带宽问题 |
| Memory Workload | 全局/共享访存量、bank conflict | SMEM 冲突高 → 加 padding；全局字节 > 理论值 → 查合并 |
| Occupancy | 理论/实际占用率 | 实际远低于理论 → 长依赖或尾部效应 |
| Warp State | long_scoreboard / mio_throttle / barrier | 前者=等显存；中者=SMEM 压力；后者=同步开销 |
| LaunchStats | 寄存器数、SMEM/block | 出现 spill 就必须回头降 tile |

## 三个必须写进报告的「反直觉」结论

1. **融合后单 kernel 平均时长上升是正常的**。总时间下降 + kernel 数下降 30%，
   平均时长必然上升。只看均值会误判成变慢。
2. **通信/访存占比高不等于损失大**（副项目同款逻辑）：要看重叠率。
   主项目对应的是「Elementwise 占比高但总时长小」——占比是相对量，必须与绝对值一起报。
3. **dram 吞吐上升可能是合并带来的，不是总量下降**。两条路径的结论完全不同，
   靠 long_scoreboard 是否下降来区分。

## 证据截图清单（占位）

```
docs/img/nsys_timeline_before.png    N/A: WSL2 无 CUPTI kernel 活动（nsys 报告 SKIPPED）/ 无计数器权限（ncu ERR_NVGPUCTRPERM）
docs/img/nsys_timeline_after.png     N/A: WSL2 无 CUPTI kernel 活动（nsys 报告 SKIPPED）/ 无计数器权限（ncu ERR_NVGPUCTRPERM）
docs/img/ncu_sol_before_after.png    N/A: WSL2 无 CUPTI kernel 活动（nsys 报告 SKIPPED）/ 无计数器权限（ncu ERR_NVGPUCTRPERM）
docs/img/ncu_bank_conflict.png       N/A: WSL2 无 CUPTI kernel 活动（nsys 报告 SKIPPED）/ 无计数器权限（ncu ERR_NVGPUCTRPERM）
```

截图纪律：两张对比图必须同窗口、同缩放、同 kernel 过滤条件，否则不可比。

## 已知坑

- **ncu 会重放 kernel**：全量采集在 7B 前向上会跑几分钟并可能 OOM。
  必须 `--kernel-name` + `--launch-count` 双重限制。
- **WSL2 下拿不到硬件计数器**（`ERR_NVGPUCTRPERM`）。这是 W0 的前置阻断项，
  `cuda_gemm/ncu_collect.sh` 会探测并直接报错，不要在这条路上耗时间。
- **nsys stats 的 CSV 有元信息前导行**，且列名随版本变化。解析器已做容错，
  但仍需在换版本后跑一次 `--demo` 与真实文件双重确认。
- **不要用 `--set full`** 日常采集。分节采集（5 个 section）已足够回答本文档的问题，
  全量采集的代价是时间，不是信息。
