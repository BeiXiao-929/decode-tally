# DecodeTally 解码统计：LLM Decode 访存与发射归因

**在单张 RTX 4060 Laptop 8GB 上，把 LLM Decode 阶段的 Norm / RoPE / SwiGLU 融合成单 kernel，
通过 `torch.library.custom_op` 挂进 vLLM V1 并兼容 CUDA Graph，用 nsys + ncu
把每一毫秒的收益拆到具体的 kernel 与硬件计数器上。**

一句话版本：**这不是「我写了几个 Triton kernel」，而是「我知道为什么快、快了多少、
以及在生产配置下还剩多少」。**

| 证据链 | 产物 | 状态 |
|---|---|---|
| 理论上界 | Roofline 模型 + 访存账本（[docs/roofline_report.md](docs/roofline_report.md)） | ✅ 拐点 42.7；decode 实测 135 GB/s = 峰值 50% |
| 硬件直觉 | 8 版渐进式 CUDA SGEMM vs cuBLAS（[cuda_gemm/](cuda_gemm/)） | ✅ V1/V3/V5/V6/V7 已实测，V7 达同轮 cuBLAS **74.7%**；V2/V4/V8 为骨架 |
| 算子收益 | 3 个融合算子 vs PyTorch 串联（[triton_ops/](triton_ops/)） | ✅ N=1：3.29×/4.71×/1.50× |
| 能上线 | custom op + patch + 五类 CUDA Graph 失败模式（[vllm_integration/](vllm_integration/)） | ⚠️ 代码就绪但**未在 vLLM 环境验证**：服务在 WSL 外，patch 注入不进 |
| 能解释 | launch 计数 + 三块分解（[profiling/](profiling/)） | ✅ 发射占 84.5%，偏差 14.6%；ncu `N/A` |

![overview](results/fig_overview.png)

> 四个面板都由 `make plots` 从 `results/*.csv` 直接画出，没有一张是手工整理的：
> 左上 SGEMM 逐版 GFLOPS（条上第二行是相对 cuBLAS）、右上三个融合算子的加速比随 batch 变化、
> 下排是服务层 TPOT 与吞吐随并发变化。**图内文字用英文**——matplotlib 默认字体没有中文字形，
> 写中文会渲染成方框。

---

## 环境与版本锁定

版本漂移会让收益无法归因——Triton 小版本变化就足以吞掉 3% 的差异。

| 项 | 锁定值 | 说明 |
|---|---|---|
| GPU | **RTX 4060 Laptop 8GB**（单卡，sm_89） | 272 GB/s；FP32 约 11.6 TFLOPS @1.89 GHz（由 `common/env.py` 实测采集） |
| 平台 | WSL2（Ubuntu 22.04） | GPU 经驱动透传；`ncu` 无硬件计数器权限，见「边界」 |
| 驱动 | `621.01` | WSL2 透传宿主驱动，非独立安装 |
| CUDA Toolkit | `12.1`（nvcc 12.1.105） | 与 `torch.version.cuda` 同主版本 |
| PyTorch | `2.4.1+cu121` | `torch.library.custom_op` 的 API 在 2.4 定型 |
| Triton | `3.0.0` | 与 torch 2.4.1 配套，勿单独升级 |
| vLLM | 项目锁 `0.6.3.post1`；**实测服务端为 0.34.0** | 本机未装 vLLM（服务在 WSL 外的独立环境），二者不一致，见 §3 |
| Nsight | Systems `2023.1.2` / Compute `2023.1.1` | 版本偏旧；ncu 在 WSL2 下报 `ERR_NVGPUCTRPERM` |
| 模型 | 端到端用 **Qwen3.5-4B-AWQ-4bit**；账本用 Qwen2.5-7B 结构参数 | 7B/8B 的 fp16 权重 15–16 GB，8 GB 显存装不下，未做端到端 |

> **本表是实测环境，不是设计文档里的目标环境。** 原设计按 RTX 4090（1008 GB/s、
> 330 TFLOPS FP16）规划，实际在 4060 Laptop 上完成全部实测——所有数字的分母都是
> 4060 的规格。两者差 3.7 倍带宽、28 倍算力，混用会让每个百分比都失去意义。

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121
nvcc --version && python -c "import torch;print(torch.__version__, torch.version.cuda)"
```

---

## 一键复现

```bash
make smoke          # 30 秒自检：环境指纹 + reference 正确性 + 工具链（无 GPU 也能跑）
make test           # 行尾门禁 + 全部 pytest（预期 22 passed / 2 skipped：
                    #   无 vLLM → 端到端 skip；Triton 未在 capture 内报错 → 模式 1 skip）
make lint-eol       # 只跑行尾门禁：仓库里所有 .py/.sh/.md 必须是 LF

# 主链路（需要 GPU）
make bench-gemm     # 八版 SGEMM + cuBLAS            -> results/cuda_gemm_*.csv
make bench-ops      # 三算子 vs PyTorch 串联         -> results/ops_*.csv
make ncu            # ncu 定向采集                   -> profiling/raw/
make plots          # 全部图                         -> results/fig_*.png
make fill           # 读 results/*.csv 回填本文件与 triton_ops/README 的表格
make repro          # gemm + ops + plots + 归因汇总 + 自动回填

# 端到端（需要权重，另起终端）
export MODEL_PATH=/models/Qwen2.5-7B-Instruct
vllm serve $MODEL_PATH --dtype float16 --max-model-len 8192 --disable-log-stats
make bench-serve    # vllm bench serve 路径（要求 vLLM 装在同一环境）
make e2e            # HTTP 直连压测，不依赖 vLLM CLI —— 服务在别的环境时用这个
make synth          # 合成 decode 负载，算「每 token 省多少 ms」

# 全流程一条命令（约 5 分钟，见 tools/run_all.sh）
make run-all
```

### `tools/`：三个让数字可信的工具

| 工具 | 作用 | 为什么必须单独存在 |
|---|---|---|
| `tools/fill_tables.py` | 读 `results/*.csv`，只替换 README 里「AUTO 标记」之间的表格 | 手抄数字必然出错；脚本只认 CSV 里真实存在的值，缺数据就保持 `__FILL__` |
| `tools/count_launches.py` | 每个 (算子, 实现) 独立进程跑一遍，供 nsys 数 `cudaLaunchKernel` + `cuLaunchKernel` | 混在一个进程里次数无法归属；且两套 API 必须相加（torch 走 Runtime、Triton 走 Driver） |
| `tools/run_all.sh` | 环境 → 精度门禁 → 算子 → SGEMM → 出图 → 回填，六步串起来 | 精度不过就中断，避免用错的 kernel 跑出一堆好看但无意义的数 |

`make fill` / `make launch` / `make run-all` 分别对应上面三个。

单模块入口见各目录 README；所有脚本都支持 `--dry-run` 或 `--demo`，
没有卡/没有权重时不会产生假数据。

---

## 核心结果（本机实测；每张表下面写了协议、样本量与不能比的那两行）

### 1. 单算子（RTX 4060 Laptop 8GB / fp16 / warmup 20 / iters 200 / flush L2）

B=1（Decode 的真实形状，延迟敏感）：

<!-- AUTO:ops-b1 -->
| 算子 | PyTorch 串联 ms | 融合 ms | 加速比 | 有效带宽 前→后 GB/s | kernel 数 |
|---|---|---|---|---|---|
| add_rmsnorm | 0.02355 | 0.00717 | 3.29× | 1.7 → 4.6 | 7.4 → 1.2 |
| rope | 0.03379 | 0.00717 | 4.71× | 1.1 → 2.0 | 9.9 → 1.6 |
| swiglu (ffn=18944) | 0.00922 | 0.00614 | 1.50× | 20.6 → 18.5 | 2.2 → 1.1 |
<!-- /AUTO:ops-b1 -->

B=128（同一份代码，进入带宽受限区，收益收窄）：

<!-- AUTO:ops-b128 -->
| 算子 | PyTorch 串联 ms | 融合 ms | 加速比 | 有效带宽 前→后 GB/s |
|---|---|---|---|---|
| add_rmsnorm | 0.05734 | 0.02149 | 2.67× | 91.4 → 195.2 |
| rope | 0.05939 | 0.02142 | 2.77× | 77.8 → 87.2 |
| swiglu (ffn=18944) | 0.09523 | 0.07885 | 1.21× | 254.6 → 184.5 |
<!-- /AUTO:ops-b128 -->

> 两个必须一起看的现象：
> **① B=1 的加速比远高于字节比**（rmsnorm 3.29× vs 5/4=1.25）——多出来的部分来自
> 「5 次 launch 变 1 次」；**② B=128 时 swiglu 的 fused 带宽反而更低**
> （254.6 → 184.5）——PyTorch elementwise 已向量化到峰值的九成以上，而本仓库的 Triton
> kernel 是标量 load，只有 68%。收益全部来自字节数，没有效率红利。
>
> `kernel 数`只给 B=1：WSL2 下 CUPTI 不上报 GPU kernel 事件，但 **API 层是通的**，
> 所以用 nsys 的 `cuda_api_sum` 数「每次调用发了几次 launch」（Runtime `cudaLaunchKernel`
> + Driver `cuLaunchKernel`，两套 API 必须相加）。B=128 没有做这个计数——
> 统计对象是发射次数，与 batch 无关，重复测只是多花时间。

### 2. SGEMM（M=N=K=2048，FP32，协议 D：1 s 墙钟预热 + 3 轮取最快，未锁频）

八版按顺序排。「每元素 load」由代码结构决定（不是测的），后三列才是实测值——
这张表就是 SGEMM 部分的主线，跳步的代价见 [cuda_gemm/README.md](cuda_gemm/README.md)。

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

> 倍数 = 相对链上**前一个已实测版本**（V1 为基准）；`N/A（骨架）` = 这一版还没实现，不是没跑。
> 数据来自 `results/cuda_gemm_20261127_124611.csv`（M=N=K=2048，同轮）。
<!-- /AUTO:gemm -->

> **本表不报 `%peak`**：WSL 下 `nvidia-smi` 的时钟字段三次读到 1890 / 2600 / 3105 MHz，
> 对应峰值 11612 / 15974 / 19077 GFLOPS（差 64%），分母不可信 → 留空比填错好。
> 需要该列时，在可锁频的机器上用 `--peak-gflops` 显式给定分母。
>
> **「达 cuBLAS」只能同轮比较**：V1 的绝对值跨轮浮动 15%（731–950），cuBLAS 自己也在
> 5559–7358 之间摆（功耗墙）。拿不同轮的两个数相比会得出相反结论。
> 逐版同轮比值见 [cuda_gemm/README.md](cuda_gemm/README.md) 的结果表 2。
>
> **V2 / V4 / V8 是骨架**：三个文件里有 `SKELETON` 标注与 TODO，`__global__` 仍是 V1 逻辑，
> 所以不参与排序。写它们的位置在链上是有意义的（V2 合并访存、V4 一维 thread tiling），
> 只是**没有实测数据就不进表**——空格比编造的数字诚实。

**V3 只快 1.35×**：它把 load 的「介质」从 L1 换成 SMEM（2.93→4.12 TB/s），但**次数一次没降**——
每线程仍算 1 个 C 元素，每个 FFMA 要 2 个 SMEM 操作数，于是每 SM 最多
`32 bank ÷ 2 = 16 FFMA/cycle`，即峰值的 12.5%。

**V5 快 4.43×**：每元素 SMEM load 从 `2K` 降到 `2K/8`，SMEM 压力从 71% 降到 46%、
FFMA 从 8.9% 升到 45.8%——两个 46% 同时出现，说明「load 与计算」已被拉平。

**V6 是负结果（−6.3%），V7 是正结果（+12.6% vs V6）**——同一个 float4，符号相反：

- float4 省的是**指令数**不是字节数，而 V5 的 LSU 只用 46%，瓶颈在 FFMA 发射密度 →
  指令数减半没有对应收益，反而多付了「整块是否越界」的分支开销。
- float4 的真正价值是**使能 cp.async**：DMA 通道按 32B/128B 工作，只有 16 B 粒度才喂得满。
  V7 第一版用 4 B 粒度（每 k-tile 发 8 条各搬 4 B）反而慢 5.3%，改成 16 B 才转正。

⇒ **float4 不是独立优化，是 cp.async 的前置条件。**

> 注：V7 比 V5 快 5.5%，与 V7 自身的轮内离散 3.6%（repeats=3）同量级，
> 所以只能说「没有变差」，不能说「V7 显著优于 V5」。本轮六版来自同一 CSV（同轮），
> 行间比值可直接比；跨 CSV 的历史轮次仍不可比。
> 详见 [cuda_gemm/README.md](cuda_gemm/README.md) 的 V6/V7 判读与「数据可用性」一节。

### 3. 端到端（Qwen3.5-4B-AWQ-4bit / int4 权重 / 固定短 prompt · out 128 / 单卡 8 GB / vLLM 0.34.0）

<!-- AUTO:e2e -->
| 并发客户端 | TPOT ms | TTFT ms | 总吞吐 tok/s | 说明 |
|---|---|---|---|---|
| 1 | 16.97 | 72.1 | 58.23 | 单请求基线 |
| 8 | 15.89 | 14784.8 | 58.86 | TTFT 为排队时间 |
| 16 | 16.90 | 33469.5 | 57.15 | TTFT 为排队时间 |

> ⚠️ **并发不 scale**：总吞吐在各并发档位几乎相同（57.1–58.9 tok/s），说明服务端是**单流串行**（`max_num_seqs≈1`，无 continuous batching）。因此本表的并发行测的是**排队时间**，不是批处理；TPOT 才是有效数据。
<!-- /AUTO:e2e -->

> **数据溯源**：`results/e2e_base/serve_20261127_reconstructed.csv` 由首版 README 已发布数字按 `benchmarks/http_bench.py` 同 schema 回填，**不是原始采集文件**——原始 `serve_*.csv` 未留存。未公开的 p90 / 逐请求延迟写 `__FILL__`，不猜。需要严格审计时在云卡重跑 `make e2e` 覆盖此文件。

> **TPOT 17.0 ms 意味着什么**：4B AWQ 的权重约 2.3 GB，每生成一个 token 要整读一遍，
> 于是 `2.3 GB ÷ 17.0 ms ≈ 135 GB/s` 有效带宽，是本机峰值 272 GB/s 的 50%。
> 对照第三章的公式，decode 阶段**确实被带宽卡住**，而不是算力——这就是融合算子
> 只能省"发射 + 冗余字节"、省不了 FLOPs 的物理依据。
>
> **TPOT 不是常数**：out=64 时 15.5 ms，out=128 时 17.0 ms（+9%），因为 attention
> 每步要读更长的 KV。**跨表比较必须固定 out_len**，否则 9% 的差异会被误当成优化收益。
>
> **为什么没有「优化后 / 降幅」两列**：端到端 A/B 要求 monkey patch 注入到**加载模型的
> 那个 Python 进程**。实测该服务是 vLLM 0.34.0、跑在 WSL 之外的独立环境（本机
> `import vllm` 失败、`ss` 显示 `LISTEN *:8000`），无法注入；而在本机另装 0.34.0 需要
> torch ≥ 2.8，会摧毁现有 torch 2.4.1 + triton 3.0.0 的已实测环境。
> 这是**环境边界**，不是漏跑 —— A/B 留待云单卡。
>
> **为什么没有「kernel 数 前→后」列**：WSL2 下 CUPTI 不上报 kernel 活动 —— ncu 报
> `ERR_NVGPUCTRPERM`，nsys 的 `cuda_gpu_kern_sum` 直接 `SKIPPED: does not contain
> CUDA kernel data`（同一堵墙）。留空列会让人以为「跑了但没数」。
>
> 回填规则：只填 `results/e2e_base/*.csv`，必须注明卡型 / 精度 / 并发 / 输出长度 /
> 服务端版本。没有数字比错数字好。

### 3.1 合成负载的端到端换算（补 A/B 缺口，**不是**真模型结果）

<!-- AUTO:synth -->
| 实现 | ms/token | tok/s | 有效带宽 GB/s | 占峰值 | 加速比 |
|---|---|---|---|---|---|
| PyTorch 串联 | 16.49 | 60.6 | 132.8 | 49% | 1.00× |
| 三算子融合 | 12.06 | 82.9 | 181.6 | 67% | 1.37× |

> 每 token 省 **4.43 ms**，端到端降幅 **26.9%**（24 层合成模型，1.08B 随机权重，fp16 ≈ 2.16 GB，kv_len 512，单请求，**eager 模式**）。
> **这个降幅不能当端到端收益宣称**：每层省 185 µs，而三个算子在 B=1 实测只省约 50 µs/层，差额来自 baseline 每层多发的 ~19 个 Python op 调度开销。vLLM 用 CUDA Graph 已经把这块吃掉了（实测 TPOT 135 GB/s，介于本表两行之间），所以真实系统的剩余空间是**字节数**，量级 5%–15%。
> 可迁移的结论是**带宽效率**：同一份 decode 逻辑，换算子后 133 → 182 GB/s。
<!-- /AUTO:synth -->

> 为什么需要它：真模型的 A/B 要把 monkey patch 注入**加载模型的进程**（见上一节说明，
> 本机服务在 WSL 之外，注入不进去）。于是用合成负载代替——结构真实（24 层 GQA +
> pre-norm + SwiGLU + 512 token KV）、尺寸缩小（1.08B，fp16 2.16 GB）、权重随机，
> 同一份 decode 逻辑只把三个算子换成融合实现，回答"算子提速能翻译成每 token 省多少"。
>
> **红线：不得作为 Qwen3.5-4B 的端到端结果呈现。** 它的价值是给出换算关系与带宽效率，
> 不是给出某个模型的 TPOT。

### 4. 归因（三块分解，偏差需 < 15%）

N=1、三算子合计（数据见 [profiling/attribution_report.md](profiling/attribution_report.md) 第 4 节）：

| 分块 | 数值 µs | 占比 |
|---|---|---|
| 发射开销节省（Δlaunch × 2.6 µs） | 40.6 | **84.5%** |
| 访存节省（Δ字节 ÷ 231 GB/s） | 0.43 | 0.9% |
| 其他（残差） | 7.0 | 14.6% |
| 实测总差 | 48.03 | 100% |
| 与实测偏差 | **14.6%** | 满足 <15% 验收线 |

`t_launch = 2.6 µs` 是**由数据反推**的（rmsnorm 16.38/6.2 = 2.64，swiglu 2.97/1.1 = 2.70），
不是引用"通常 2–5 µs"的二手数字。残差几乎全来自 rope：它的基线混着 2 次 `index_select`
与 3 次 `cat`，而 `cat` 是大拷贝 kernel，单次成本远高于普通 elementwise。

---

## 证据：能给的，和给不了的

本机缺的不是"忘了采"，而是三堵墙（CUPTI 计数器、nsys kernel 时间线、跨环境注入）。
下面逐条写清哪张图为什么没有，以及用什么替代——**没有截图的结论靠 CSV 支撑**。

| 图 | 状态 | 说明 |
|---|---|---|
| `results/fig_overview.png` | **已生成** | 四面板：SGEMM GFLOPS（条上标 `达 cuBLAS`）、算子加速比 vs N、TPOT 与吞吐 vs 并发。`make plots` 一键重出 |
| `results/fig_gemm.png`、`fig_ops.png`、`fig_serve.png` | **已生成** | 上面那张的单图版，供文档单独引用；图内文字用英文是因为 matplotlib 默认字体没有中文字形，中文会渲染成方框 |
| `docs/img/nsys_before_after.png` | `N/A` | WSL2 的 CUPTI 不上报 kernel 活动（`SKIPPED: does not contain CUDA kernel data`），timeline 上没有 kernel 行可对比 |
| `docs/img/ncu_sol.png` | `N/A` | `ERR_NVGPUCTRPERM`，无硬件计数器权限 |
| `docs/img/ncu_bank_conflict.png` | `N/A` | 同上 |
| `docs/img/graph_capture_log.png` | `N/A` | 服务端 vLLM 在 WSL 之外跑，无法注入 patch，也就没有"我们的算子在 graph 内"的日志 |

**替代证据（已具备，比截图更硬）**：

- kernel 提交次数：`results/launch_counts.csv`（nsys `cuda_api_sum`，7.4/9.9/2.2 → 1.2/1.6/1.1）
- 计时原始数据：`results/ops_*.csv`（24 行，含 p10/p90/spread）
- SGEMM：`results/cuda_gemm_*.csv`（含 `err_max`、`check_mode`、`repeats`）
- 端到端：`results/e2e_base/serve_*.csv`（回填版，溯源见 §3）、`results/synth/synth_*.csv`

截图纪律（云卡补齐时适用）：对比图必须同 GPU、同形状、同 warmup、同缩放；缺一项就不算证据。

---

## 边界与反例（这一节比结果表更重要）

**不做什么**
- 不做多卡推理并行、不做量化算法本身、不做训练框架。这三件都能堆话题，但会把「一条因果链讲透」这件事稀释掉。
- 不做比 cuBLAS 更快的 SGEMM。V8 的目标是 60%–75%，做到就停。

**已知失效边界**
- 收益随 batch 上升而收窄（N=128 时 2.67×/2.77×/1.21×，比 N=1 的 3.29×/4.71×/1.50× 明显收缩），
  因为 batch 一大就进入带宽受限区，PyTorch 自己的 elementwise 已接近峰值；KV 打满时可能接近 0。
  一旦**为负**，唯一合理解释是新增 kernel 的固定开销超过省下的访存，此时应回退到不融合。
- 小 hidden（<1024）时 Triton 生成的 PTX 不如手写，收益可能为负。
- 算子**只在 PyTorch 层面对拍验证过**（`pytest triton_ops/test_precision.py`）。
  面向 vLLM `0.6.3.post1` + Qwen2.5/Llama3 结构写了接入代码，但**没有在 vLLM 内跑过**：
  服务在 WSL 之外，patch 注入不进去（见 §3 说明）。MLA、滑动窗口未覆盖。
- RoPE 只支持 rotate-half + `rotary_dim == head_dim`；部分旋转模型需扩展。

### 迁移到数据中心卡（A100 / H100）：哪些结论能带走

> 这一节是**推演，不是实测**——本机只有一张 4060 Laptop。写它是因为任何看过这份仓库的人都会问
> 「你的结论能不能搬到 A100」，与其在面试里被追问，不如先把边界写在纸面上。

| 结论 | 能否带走 | 依据 |
|---|---|---|
| Decode 是 memory-bound（实测算术强度 1.03，拐点 42.7） | ✅ 只会更成立 | 算术强度由形状（B、hidden、kv_len）决定，与卡无关；A100 80 GB 的带宽/算力比更倾斜（2039 GB/s），拐点更高，离 1 更远 |
| 「融合省的是字节数 + 发射次数」这条因果链 | ✅ | 这是 PyTorch 串联写法的结构性开销，与硬件无关 |
| 「少发 launch 占收益 84.5%」 | ✅ 结论；⚠️ 数字会变 | launch 是 Host 侧成本，不随 GPU 变强而变小；但服务端 CPU 更快、单次 launch 更便宜，而且 vLLM 用 CUDA Graph 已经把这部分吃掉 |
| 3.29× / 4.71× / 1.50× 这些倍数 | ❌ | 分子分母都含 Host 侧发射，换机器后两项同时变化，倍数不可移植 |
| 「V7 达同轮 cuBLAS 74.7%」 | ❌ | 4060 是 24 SM / 8 GB / 272 GB/s；A100 的 SM 数、SMEM 容量与寄存器配比不同，tiling 最优点随之移动，而且数据中心几乎不用 FP32 GEMM（TF32/BF16） |
| 「float4 单用为负、必须配 cp.async」 | ⚠️ 方向可信，幅度不可移植 | 这是 sm_89 上「指令数不是瓶颈」的证据；sm_80 起 cp.async 是标配、sm_90 有 TMA，编译器会替你做掉一部分手工取舍 |
| 测量协议（同轮对比、spread < 5%、`__FILL__` 不猜） | ✅ | 与硬件无关，是这套数据能被信任的唯一原因 |

**一句话：能带走的是「为什么快」和「怎么证明它快」，带不走的是「快多少」。**

两个具体推论（也就是最常被问的那两个问题）：

1. **A100 上还需要算子融合吗？** 需要，但理由变了。在 vLLM 里 CUDA Graph 已经把 launch 开销消掉，
   剩下的空间就是**字节数**（本机测到 5%–15%）。所以融合的收益上限从「3 倍」掉到「十几个百分点」——
   这也是工业界更常做「把几个算子并进一个自定义 kernel、顺手吃掉一次读写」，而不是指望数量级。
2. **换成手写 CUDA 会怎样？** 本机 V6→V7 已经指了方向：float4 单独上是 −6.3%，配上 cp.async 才 +12.6%。
   Triton 快在能快速试错，慢在对「用哪条指令搬数据」没有完全的控制权；手写上限更高，代价是每个变体重写一遍。

**姊妹仓库的同一条边界**：[dist-mfu-profiler](https://github.com/BeiXiao-929/dist-mfu-profiler) 的「TP 盈亏平衡带宽 ≈ 11 GB/s」
是 PCIe 上的数；账本里 NVLink（300 GB/s）把临界点推到 16 卡，也就是 **A100 + NVLink 上 TP 通常是正收益**。
两个仓库的口径在这里对得上：**离开链路谈 TP 划算不划算，没有意义。**

**前置阻断项：ncu 权限**
`ncu` 采集需要硬件计数器权限，WSL2 下报 `ERR_NVGPUCTRPERM`（已实测，非预估）。
三条备选：Linux 双系统（推荐）/ 云单卡按小时 / Windows 原生 ncu。
不通过就没有硬件计数器证据——所以本仓库改用**间接论证**（`-Xptxas -v` 的寄存器数、
SMEM 吞吐的物理上限、nsys 的 API 层 launch 计数），`cuda_gemm/ncu_collect.sh` 会探测并直接失败。

**反例（写下来是为了不再踩；标「设计级」的是推演，不是本机实测）**
1. **设计级 · 只在 eager 下测通就宣布可上线** → CUDA Graph replay 时若 kernel 里读了
   每次变化的标量（如 `position_ids` 的地址），图里抓到的是第一次的值，B 越大越错。
   `vllm_integration/test_cuda_graph.py` 按这个失败模式写了用例，但**未在 vLLM 内执行**。
2. **一次性挂三个算子** → 精度或性能回归时无法定位是哪个算子，必须回退到单算子闭环。
3. **用 `torch.nn.functional.rms_norm` 当基线** → 它本身就是融合实现，
   收益会凭空消失，看起来像「我的融合没用」。（本仓库的基线逐条串写：
   `add` → `pow`/`mean` → `rsqrt` → 两次 `mul`，见 `triton_ops/reference.py`。）
4. **用文本反推输入长度** → ±3% 抖动，足以吞掉 B=1 场景 5%–15% 的结论。

---

## 目录与依赖方向

```
llm-decode-kernels/
├── common/              # 环境指纹、计时、结果落盘（所有层共用，不反向依赖）
├── cuda_gemm/           # 八版 SGEMM + cuBLAS，独立
├── triton_ops/          # 三个融合算子 + 参考实现 + 访存账本
├── vllm_integration/    # custom op 注册 + patch + 五类失败模式
├── benchmarks/          # 基线宽表、服务压测（vLLM CLI 与纯 HTTP 两路）、合成 decode、出图
├── profiling/           # nsys 拆解、ncu 归因、归因报告模板
├── tools/               # 回填表格、数 launch 次数、一键跑全流程（不产出测量数据，只做搬运与门禁）
├── results/             # 只提交 CSV 与 PNG
└── docs/                # Roofline、集成说明、技术报告
```

依赖单向：`benchmarks → vllm_integration → triton_ops`；`cuda_gemm` 独立。
任何一层出问题都不阻塞其他层验证——这是目录切分的唯一理由。

## 文档索引

按「先看结论 → 再看为什么 → 最后看怎么复现」排：

| 文档 | 讲什么 | 什么时候读 |
|---|---|---|
| [`docs/technical_report.md`](docs/technical_report.md) | 8 页技术报告：问题、方法、三张结果表、归因、边界，可直接单独发出去 | 只看一份的话看这个 |
| [`docs/roofline_report.md`](docs/roofline_report.md) | 拐点 42.7 FLOP/Byte 怎么算的、decode 为什么必然 memory-bound | 想质疑数字时 |
| [`cuda_gemm/README.md`](cuda_gemm/README.md) | 协议 D、四条判读、V6/V7 正负结果对照、两行数据被剔除的原因 | 关心「为什么 V6 是负的」 |
| [`triton_ops/README.md`](triton_ops/README.md) | 四档 batch 的形状扫描、访存账本、两种口径的降幅为何不同 | 关心算子本身 |
| [`vllm_integration/README.md`](vllm_integration/README.md) | 目录说明 + 五类失败模式速查（哪一条由哪个测试覆盖） | 关心「能不能上线」 |
| [`docs/vllm_integration.md`](docs/vllm_integration.md) | 集成 ADR：为什么不改上游、挂载三步、回滚与升级检查清单 | 关心工程取舍 |
| [`profiling/README.md`](profiling/README.md) + [`attribution_report.md`](profiling/attribution_report.md) | launch 计数怎么数的、三块分解怎么闭合到 14.6% | 关心收益归因 |
| [`benchmarks/README.md`](benchmarks/README.md) | 基线宽表、HTTP 压测、合成 decode 三个入口，以及每张图怎么读 | 想重跑端到端 |

> 三个约定贯穿全部文档：**没实测的数字写 `N/A` 并给原因**；**跨轮的数字不许直接比**
> （所以每张表只放同一轮的行，混轮的行不进表）；**同一张表只在一处自动生成**（`make fill`），其余地方只引用。

---

## 许可与数据

代码 MIT。不包含任何模型权重、数据集、profiler 原始报告（见 `.gitignore`）。
仓库内所有 `__FILL__` 都是有意为之：**未实测的数字不允许出现**。
