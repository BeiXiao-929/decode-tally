# DecodeTally 解码统计：LLM Decode 算子融合与性能归因

| | |
|---|---|
| **这是什么** | 面向 LLM Decode 阶段的 Triton 融合算子库（Add-RMSNorm / RoPE / SwiGLU）、渐进式 CUDA SGEMM 与 `torch.library.custom_op` vLLM V1 集成插件 |
| **当前状态** | 单算子基准（L2 flush）、`nsys` 双 API 发射拆解、5 类 CUDA Graph 失效模式单测与 5 阶段 SGEMM（V7 达 cuBLAS 74.7%）已实测；vLLM 真机 E2E A/B 与 `ncu` 硬件计数器待原生 Linux 环境补测 |
| **核心实测结果** | Decode 实测带宽 **135 GB/s（峰值 50%）**；融合收益中 **84.5%** 来自消除 kernel launch（N=1 加速 1.50×–4.71×） |
| **怎么复现** | `make smoke`（纯 CPU 自检）→ `make repro`（需 GPU，约 5 分钟） |

姊妹仓库：[serve-tally](https://github.com/BeiXiao-929/serve-tally) 测服务层并发与瓶颈迁移；
[train-tally](https://github.com/BeiXiao-929/train-tally) 算训练侧显存、通信与 MFU。

这份仓库想说清楚三件事：为什么这些算子快、快多少，以及放到生产配置里还剩多少。
写了几个 Triton kernel 本身不是重点。

---

## 核心结果

全部实测在 **RTX 4060 Laptop 8GB / fp16** 上完成，分母见[环境与版本锁定](#环境与版本锁定)；
协议、逐版推导与正负对照下沉到各子文档。

### 1. 单算子（warmup 20 / iters 200 / flush L2）

B=1（Decode 的真实形状，延迟敏感）：

<!-- AUTO:ops-b1 -->
| 算子 | PyTorch 串联 ms | 融合 ms | 加速比 | 有效带宽 前→后 GB/s | kernel 数 |
|---|---|---|---|---|---|
| add_rmsnorm | 0.02355 | 0.00717 | 3.29× | 1.7 → 4.6 | 7.4 → 1.2 |
| rope | 0.03379 | 0.00717 | 4.71× | 1.1 → 2.0 | 9.9 → 1.6 |
| swiglu (ffn=18944) | 0.00922 | 0.00614 | 1.50× | 20.6 → 18.5 | 2.2 → 1.1 |
<!-- /AUTO:ops-b1 -->

> B=1 的收益远高于字节比（rmsnorm 3.29× vs 5/4=1.25）：多出来的部分来自「5 次 launch 变 1 次」。
> 推导与 launch 计数口径见 [triton_ops/README.md](triton_ops/README.md)。

B=128（同一份代码，进入带宽受限区，收益收窄）：

<!-- AUTO:ops-b128 -->
| 算子 | PyTorch 串联 ms | 融合 ms | 加速比 | 有效带宽 前→后 GB/s |
|---|---|---|---|---|
| add_rmsnorm | 0.05734 | 0.02149 | 2.67× | 91.4 → 195.2 |
| rope | 0.05939 | 0.02142 | 2.77× | 77.8 → 87.2 |
| swiglu (ffn=18944) | 0.09523 | 0.07885 | 1.21× | 254.6 → 184.5 |
<!-- /AUTO:ops-b128 -->

> 收益随 N 收窄但降不到字节比，swiglu 的 fused 带宽反而更低（254.6 → 184.5）——
> 两条原因（发射仍主导 / 标量 load vs float4）见 [triton_ops/README.md](triton_ops/README.md) 的三条判读。
>
> `kernel 数`只给 B=1：WSL2 下 CUPTI 不上报 GPU kernel 事件，但 API 层是通的，
> 所以数的是 nsys `cuda_api_sum` 里的 launch 次数（Runtime + Driver 两套 API 相加）。B=128 不需要重复测。

### 2. SGEMM（M=N=K=2048，FP32，协议 D：1 s 墙钟预热 + 3 轮取最快，未锁频）

八版按顺序排。「每元素 load」由代码结构决定（不是测的），后三列才是实测值。

<!-- AUTO:gemm -->
| 版本 | 核心改动 | 每元素 load（全局 / SMEM） | GFLOPS@2048 | 倍数 | 达 cuBLAS |
|---|---|---|---|---|---|
| V1 | 每线程 1 元素 | **2K** / 0 | 783.5 | 1.00×（基准） | 11.8% |
| V2 | warp 内合并访存 | 2K / 0 | N/A（骨架） | — | — |
| V3 | SMEM block tiling | **2K/32** / 2K | 1055.6 | 1.35× | 16.0% |
| V4 | 每线程 4 元素 | 2K/32 / 2K/4 | N/A（骨架） | — | — |
| V5 | 每线程 8×8 | 2K/32 / **2K/8** | 4681.1 | 4.43× | 70.8% |
| V6 | float4 向量化 | 同上 | 4387.4 | 0.94× ⚠️ | 66.4% |
| V7 | 双缓冲 + 16B cp.async | 同上 | 4940.3 | 1.13× | 74.7% |
| V8 | warp tiling + padding | 同上 | N/A（骨架） | — | — |
| cuBLAS | 对照组 | — | 6610.4 | — | 100% |

> 倍数 = 相对链上**前一个已实测版本**（V1 为基准）；`※` = 分子分母来自不同 CSV，只能当量级看；`N/A（骨架）` = 这一版还没实现，不是没跑。
> 数据来自 `results/cuda_gemm_20261127_124611.csv`（M=N=K=2048，同轮）。
<!-- /AUTO:gemm -->

> `达 cuBLAS` **只能同轮比较**——V1 的绝对值跨轮浮动 15%、cuBLAS 自己在 5559–7358 之间摆（功耗墙），
> 拿不同轮的两个数相比会得出相反结论。
>
> 不可比项：`N/A（骨架）` = 这一版还没实现，不是没跑；本表不报 `%peak`（时钟字段三次读到
> 1890/2600/3105 MHz，分母不可信）。逐版推导与 V6/V7 正负对照见 [cuda_gemm/README.md](cuda_gemm/README.md)。

### 3. 端到端（Qwen3.5-4B-AWQ-4bit / int4 权重 / 固定短 prompt · out 128 / 单卡 8 GB / vLLM 0.34.0）

4B AWQ 的权重约 2.3 GB，每生成一个 token 要整读一遍：`2.3 GB ÷ 17.0 ms ≈ 135 GB/s`，是本机峰值 272 GB/s 的 50%。
decode **被带宽卡住而不是算力**——这是「融合只能省发射与冗余字节、省不了 FLOPs」的物理依据。

<!-- AUTO:e2e -->
| 并发客户端 | TPOT ms | TTFT ms | 总吞吐 tok/s | 说明 |
|---|---|---|---|---|
| 1 | 16.97 | 72.1 | 58.23 | 单请求基线 |
| 8 | 15.89 | 14784.8 | 58.86 | TTFT 为排队时间 |
| 16 | 16.90 | 33469.5 | 57.15 | TTFT 为排队时间 |

> ⚠️ **并发不 scale**：总吞吐在各并发档位几乎相同（57.1–58.9 tok/s），说明服务端是**单流串行**（`max_num_seqs≈1`，无 continuous batching）。因此本表的并发行测的是**排队时间**，不是批处理；TPOT 才是有效数据。
<!-- /AUTO:e2e -->

> **源：`results/e2e_base/serve_20261127_reconstructed.csv`——回填，不是原始采集。** 该 CSV 由首版 README 已发布数字按 `benchmarks/http_bench.py` 同 schema 重建，原始文件未留存。
> 没有「优化后/降幅」「kernel 数」「p90」三列的原因、以及哪些行不可比，见 [docs/data_availability.md](docs/data_availability.md)。

### 3.1 合成负载的端到端换算（补 A/B 缺口，**不是**真模型结果）

<!-- AUTO:synth -->
| 实现 | ms/token | tok/s | 有效带宽 GB/s | 占峰值 | 加速比 |
|---|---|---|---|---|---|
| PyTorch 串联 | 16.49 | 60.6 | 132.8 | 49% | 1.00× |
| 三算子融合 | 12.06 | 82.9 | 181.6 | 67% | 1.37× |

> 每 token 省 **4.43 ms**，端到端降幅 **26.9%**（24 层合成模型，1.08B 随机权重，fp16 ≈ 2.16 GB，kv_len 512，单请求，**eager 模式**）。
> 这个降幅不是端到端收益：每层省 185 µs，而三个算子在 B=1 实测只省约 50 µs/层，差额来自 baseline 每层多发的 ~19 个 Python op 调度开销。vLLM 用 CUDA Graph 已经把这块吃掉了（端到端实测带宽介于本表两行之间），所以真实系统的剩余空间是**字节数**，量级 5%–15%。
> 可迁移的结论是**带宽效率**：同一份 decode 逻辑，换算子后 133 → 182 GB/s。
<!-- /AUTO:synth -->

> 用它替代真模型 A/B 的原因（patch 注入不进加载模型的进程）见 [docs/data_availability.md](docs/data_availability.md)。

### 4. 归因（三块分解，偏差需 < 15%）

N=1、三算子合计（推导见 [profiling/attribution_report.md](profiling/attribution_report.md) 第 4 节）：

| 分块 | 数值 µs | 占比 |
|---|---|---|
| 发射开销节省（Δlaunch × 2.6 µs） | 40.6 | **84.5%** |
| 访存节省（Δ字节 ÷ 231 GB/s） | 0.43 | 0.9% |
| 其他（残差） | 7.0 | 14.6% |
| 实测总差 | 48.03 | 100% |
| 与实测偏差 | **14.6%** | 满足 <15% 验收线 |

> `t_launch = 2.6 µs` 是由数据**反推**的（rmsnorm 16.38/6.2 = 2.64，swiglu 2.97/1.1 = 2.70），
> 不是引用「通常 2–5 µs」。残差几乎全来自 rope：它的基线混着 2 次 `index_select` 与 3 次 `cat`，
> 而 `cat` 是大拷贝 kernel，单次成本远高于普通 elementwise。

---

## 跨仓库口径对照：三个「字节 ÷ 时间」不是一回事

| 仓库 | 算式 | 分母是什么 | 本机典型值 |
|---|---|---|---|
| decode-tally（本仓库） | 权重字节 ÷ TPOT | 单请求、单 token 的时间 | 2.3 GB ÷ 17.0 ms ≈ **135 GB/s** |
| [serve-tally](https://github.com/BeiXiao-929/serve-tally) | tok/s × (权重/B + ctx·KV) | 聚合吞吐折算到每秒 | 待 P1 实测（`eff_bw_gbps`） |
| [train-tally](https://github.com/BeiXiao-929/train-tally) | 通信字节 ÷ 通信时间 | 单次集合通信的链路时间 | ≈ **11 GB/s**（PCIe，TP 盈亏线） |

三者都是字节除以时间，**分母完全不同**：本仓库是单流单 token，serve 是聚合吞吐，train 是链路有效带宽。
所以 135 GB/s 与 11 GB/s 不构成「谁快谁慢」，只说明「decode 已用到 HBM 的一半」和「PCIe 只有 HBM 的 4%」。
**跨仓库引用这三条必须带分母**，否则读者会把它们当成同一个指标。

### 迁移到数据中心卡（A100 / H100）

结论能带走的是原因和验证方法，带不走的是具体倍数——逐条推演见 [docs/portability.md](docs/portability.md)。

---

## 证据：已生成的图与缺失的替代材料

| 图 | 状态 | 说明 |
|---|---|---|
| `results/fig_overview.png` | **已生成** | 四面板：SGEMM GFLOPS、算子加速比 vs N、TPOT 与吞吐 vs 并发；`make plots` 一键重出 |
| `results/fig_gemm.png`、`fig_ops.png`、`fig_serve.png` | **已生成** | 上面那张的单图版，供文档单独引用 |
| `docs/img/nsys_before_after.png` | `N/A` | WSL2 的 CUPTI 不上报 kernel 活动（`SKIPPED: does not contain CUDA kernel data`），timeline 上没有 kernel 行 |
| `docs/img/ncu_sol.png`、`ncu_bank_conflict.png` | `N/A` | `ERR_NVGPUCTRPERM`，无硬件计数器权限 |
| `docs/img/graph_capture_log.png` | `N/A` | 服务端 vLLM 在 WSL 之外跑，patch 注入不进 |

![overview](results/fig_overview.png)

> 图内文字用英文：matplotlib 默认字体没有中文字形，写中文会渲染成方框；图注用中文，写清回答什么问题、
> 数据来自哪个 CSV、读图注意什么。每张图都由 `make plots` 从 `results/*.csv` 直出，不缺数据就不手绘。
>
> 缺图的替代材料是 CSV：`results/launch_counts.csv`（launch 次数）、`results/ops_*.csv`（含 p10/p90/spread）、
> `results/cuda_gemm_*.csv`（含 `err_max`、`check_mode`、`repeats`）、`results/e2e_base/serve_*.csv`（回填，溯源见 §3）。

---

## 边界

**一句话**：收益来自「少发 launch + 少读字节」，不来自算力——batch 一大就收窄，KV 打满时可能趋零；
本机没有 ncu 计数器，也没有在 vLLM 内验证过集成。

| 想知道 | 去哪 |
|---|---|
| 哪些做法会出错、失效边界在哪、什么时候该回退 | [PITFALLS.md](PITFALLS.md) |
| 搬到 A100 / H100，哪些结论能带走 | [docs/portability.md](docs/portability.md) |
| 哪一列是实测、哪一列是回填、哪张图缺失 | [docs/data_availability.md](docs/data_availability.md) |
| 技术报告（可单独发出去） | [docs/technical_report.md](docs/technical_report.md) |

不做三件事：多卡推理并行、量化算法本身、训练框架。SGEMM 聚焦内存层级与指令发射演化（已实测的 V1/V3/V5/V6/V7 中，V7 达 cuBLAS 74.7%，V2/V4/V8 保留对照骨架），不做比 cuBLAS 更快的通用矩阵乘——把主题聚焦在「一条因果链讲透」。

---

## 快速开始

三段按硬件需求分开：**自检**（无 GPU）→ **无卡可跑**（只读已有 CSV）→ **需卡**（产生新数字）。

```bash
# ① 自检：不需要 GPU，30 秒
make smoke          # 环境指纹 + reference 正确性 + 工具链
make test           # 行尾门禁 + 全部 pytest（预期 22 passed / 2 skipped）
make lint-eol       # 只跑行尾门禁

# ② 无卡可跑：只读 results/*.csv，不出新数字
make plots          # 全部图 -> results/fig_*.png
make fill           # 回填本文件与 triton_ops/README 的 AUTO 表
make report         # plots + fill

# ③ 需卡：产生新数字
make bench-gemm     # 八版 SGEMM + cuBLAS            -> results/cuda_gemm_*.csv
make bench-ops      # 三算子 vs PyTorch 串联         -> results/ops_*.csv
make ncu            # ncu 定向采集                   -> profiling/raw/（本机在权限处失败）
make repro          # gemm + ops + plots + 归因 + 回填（约 5 分钟）
make run-all        # 全流程一条命令，见 tools/run_all.sh

# ③b 需卡 + 权重 + 已起服务：端到端
export MODEL_PATH=/models/Qwen2.5-7B-Instruct
vllm serve $MODEL_PATH --dtype float16 --max-model-len 8192 --disable-log-stats
make bench-serve    # vllm bench serve 路径（要求 vLLM 装在同一环境）
make e2e            # HTTP 直连压测，服务在别的环境时用这个
make synth          # 合成 decode 负载，算「每 token 省多少 ms」
```

### 环境与版本锁定

版本漂移会让收益无法归因——Triton 小版本变化就足以吞掉 3% 的差异。

| 项 | 锁定值 | 说明 |
|---|---|---|
| GPU | **RTX 4060 Laptop 8GB**（单卡，sm_89） | 272 GB/s；FP32 约 11.6 TFLOPS @1.89 GHz（`common/env.py` 实测采集） |
| 平台 | WSL2（Ubuntu 22.04） | GPU 经驱动透传；`ncu` 无硬件计数器权限 |
| 驱动 | `621.01` | WSL2 透传宿主驱动，非独立安装 |
| CUDA Toolkit | `12.1`（nvcc 12.1.105） | 与 `torch.version.cuda` 同主版本 |
| PyTorch | `2.4.1+cu121` | `torch.library.custom_op` 的 API 在 2.4 定型 |
| Triton | `3.0.0` | 与 torch 2.4.1 配套，勿单独升级 |
| vLLM | 项目锁 `0.6.3.post1`；**实测服务端 0.34.0** | 本机未装 vLLM（服务在 WSL 外的独立环境），二者不一致 |
| Nsight | Systems `2023.1.2` / Compute `2023.1.1` | 版本偏旧；ncu 在 WSL2 下报 `ERR_NVGPUCTRPERM` |
| 模型 | 端到端 **Qwen3.5-4B-AWQ-4bit**；账本用 Qwen2.5-7B 结构参数 | 7B/8B 的 fp16 权重 15–16 GB，8 GB 显存装不下，未做端到端 |

> **本表是实测环境，不是设计文档里的目标环境。** 原设计按 RTX 4090（1008 GB/s、330 TFLOPS FP16）规划，
> 实际在 4060 Laptop 上完成全部实测——所有数字的分母都是 4060 的规格。
> 两者差 3.7 倍带宽、28 倍算力，混用会让每个百分比都失去意义。

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121
nvcc --version && python -c "import torch;print(torch.__version__, torch.version.cuda)"
```

### `tools/`：三个让数字可信的工具

| 工具 | 作用 | 为什么单独做一个工具 |
|---|---|---|
| `tools/fill_tables.py` | 读 `results/*.csv`，只替换 README 里 AUTO 标记之间的表格 | 手抄数字必然出错；脚本只认 CSV 里真实存在的值，缺数据就保持 `__FILL__` |
| `tools/count_launches.py` | 每个 (算子, 实现) 独立进程跑一遍，供 nsys 数 launch | 混在一个进程里次数无法归属；且 Runtime 与 Driver 两套 API 必须相加 |
| `tools/run_all.sh` | 环境 → 精度门禁 → 算子 → SGEMM → 出图 → 回填，六步串起来 | 精度不过就中断，避免用错的 kernel 跑出一堆好看但无意义的数 |

`make fill` / `make launch` / `make run-all` 分别对应上面三个。单模块入口见各目录 README；
所有脚本都支持 `--dry-run` 或 `--demo`，没有卡/没有权重时不会产生假数据。

---

## 目录与依赖方向

```
decode-tally/
├── common/              # 环境指纹、计时、结果落盘（所有层共用）
├── cuda_gemm/           # 渐进式 SGEMM（5 版实测 + 3 版对照骨架）+ cuBLAS，独立
├── triton_ops/          # 三个融合算子 + 参考实现 + 访存账本
├── vllm_integration/    # custom op 注册 + patch + 五类失败模式
├── benchmarks/           # 基线宽表、服务压测、合成 decode、出图
├── profiling/           # nsys 拆解、ncu 归因、归因报告
├── tools/               # 回填、数 launch、全流程门禁（职责见上表）
├── results/             # 只提交 CSV 与 PNG
└── docs/                # Roofline、集成说明、技术报告、数据可用性、可迁移性
```

依赖单向：`benchmarks → vllm_integration → triton_ops`；`cuda_gemm` 独立。
任何一层出问题都不阻塞其他层验证——这是目录切分的唯一理由。

## 文档索引

**读者路径**（先对号入座，再往下点）：

- **想复现** → [快速开始](#快速开始) 的三段命令 + [cuda_gemm/README.md](cuda_gemm/README.md)、[triton_ops/README.md](triton_ops/README.md)
- **想质疑** → [docs/roofline_report.md](docs/roofline_report.md)（拐点怎么算）+ [docs/data_availability.md](docs/data_availability.md)（哪一列是实测）
- **想上线** → [vllm_integration/README.md](vllm_integration/README.md)（五类失败模式）+ [docs/vllm_integration.md](docs/vllm_integration.md)（ADR 与回滚）

| 文档 | 讲什么 | 什么时候读 |
|---|---|---|
| [`docs/technical_report.md`](docs/technical_report.md) | 8 页技术报告：问题、方法、三张结果表、归因、边界，可直接单独发出去 | 只看一份的话看这个 |
| [`docs/roofline_report.md`](docs/roofline_report.md) | 拐点 42.7 FLOP/Byte 怎么算的、decode 为什么必然 memory-bound | 想质疑数字时 |
| [`docs/data_availability.md`](docs/data_availability.md) | 哪一列是实测、哪一列是回填、为什么缺那几列、哪些行不可比 | 想审计数据时 |
| [`docs/portability.md`](docs/portability.md) | 搬到 A100/H100 哪些结论能带走、哪些倍数不能 | 关心迁移时 |
| [`PITFALLS.md`](PITFALLS.md) | 反例、失效边界、什么时候该回退 | 准备动手前 |
| [`cuda_gemm/README.md`](cuda_gemm/README.md) | 协议 D、四条判读、V6/V7 正负对照、剔除的两行 | 关心「为什么 V6 是负的」 |
| [`triton_ops/README.md`](triton_ops/README.md) | 四档 batch 扫描、访存账本两个口径、三条判读 | 关心算子本身 |
| [`vllm_integration/README.md`](vllm_integration/README.md) | 目录说明 + 五类失败模式速查 | 关心「能不能上线」 |
| [`docs/vllm_integration.md`](docs/vllm_integration.md) | 集成 ADR：为什么不改上游、挂载三步、回滚检查清单 | 关心工程取舍 |
| [`profiling/README.md`](profiling/README.md) + [`attribution_report.md`](profiling/attribution_report.md) | launch 计数怎么数的、三块分解怎么闭合到 14.6% | 关心收益归因 |
| [`benchmarks/README.md`](benchmarks/README.md) | 基线宽表、HTTP 压测、合成 decode 三个入口 | 想重跑端到端 |

> 三个约定贯穿全部文档：**没实测的数字写 `N/A` 并给原因**；**跨轮的数字不许直接比**；
> **同一张表只在一处自动生成**（`make fill`），其余地方只引用。
> 回填不等于实测——`make fill` 只搬运 `results/*.csv` 里已有的值，AUTO 块旁标注了该 CSV
> 是「实测采集」还是「按已发布数字重建」（目前只有 §3 端到端表属于后者）。

---

## 许可与数据

代码 MIT。不包含任何模型权重、数据集、profiler 原始报告（见 `.gitignore`）。
仓库内所有 `__FILL__` 都是有意为之：**未实测的数字不允许出现**。
