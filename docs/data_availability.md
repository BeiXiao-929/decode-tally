# 数据可用性：哪一列是实测、哪一列是回填、为什么缺那几列

主 README 的每张表都在这里有一行溯源。规则只有一条：**表里的数字必须能追到 `results/` 下的某个文件，
且该文件是「原始采集」还是「按已发布数字重建」必须写明。**

## 一、总表：每张表的源

| 主 README 的表 | 源文件 | 采集方式 | 可信度 |
|---|---|---|---|
| §1 单算子 B=1 / B=128 | `results/ops_20261127_125105.csv` | **原始采集**，24 行含 p10/p90/spread | 高：同轮、spread < 5% |
| §2 SGEMM 八版 | `results/cuda_gemm_20261127_124611.csv` | **原始采集**，3 轮取最快 | 高：表内同轮；跨轮不可比 |
| §3 端到端 | `results/e2e_base/serve_20261127_reconstructed.csv` | **回填**（按首版 README 已发布数字重建同 schema） | 中：schema 一致、数值未重测 |
| §3.1 合成负载 | `results/synth/synth_*.csv` | **原始采集**，eager 模式 | 中：结构真实但权重随机，非具体模型 |
| §4 归因三块分解 | `results/launch_counts.csv` + `profiling/attribution_report.md` | **原始采集**（nsys API 层）+ 手算闭合 | 中：闭合偏差 14.6%，贴近 15% 验收线 |

「回填」不等于「实测」。`make fill` 只搬运 CSV 里已有的值，不产生数字；
`AUTO` 块旁边的脚注写的是**该 CSV 的来路**。目前只有 §3 一处是回填。

## 二、§3 端到端：三列缺失与一条不可比

### 1. 没有「优化后 / 降幅」两列

端到端 A/B 要求 monkey patch 注入到**加载模型的那个 Python 进程**。实测该服务是 vLLM 0.34.0、
跑在 WSL 之外的独立环境（本机 `import vllm` 失败、`ss` 显示 `LISTEN *:8000`），无法注入；
而在本机另装 0.34.0 需要 torch ≥ 2.8，会摧毁现有 torch 2.4.1 + triton 3.0.0 的已实测环境。

这是**环境边界**，不是漏跑——A/B 留待云单卡。

### 2. 没有「kernel 数 前→后」列

WSL2 下 CUPTI 不上报 kernel 活动：`ncu` 报 `ERR_NVGPUCTRPERM`，nsys 的 `cuda_gpu_kern_sum`
直接 `SKIPPED: does not contain CUDA kernel data`（同一堵墙）。留一个空列会让人以为「跑了但没数」。

### 3. 没有 p90 / 逐请求延迟

原始采集文件未留存，回填时只填了 README 已发布过的 p50 类数字，其余写 `__FILL__`，不猜。
需要严格审计时在云卡重跑 `make e2e` 覆盖此文件。

### 4. TPOT 不是常数：跨表比较必须固定 out_len

out=64 时 15.5 ms，out=128 时 17.0 ms（+9%），因为 attention 每步要读更长的 KV。
把不同 out_len 的 TPOT 放在一张表里，9% 的差异会被误当成优化收益。

### 5. 为什么用合成负载补 A/B 缺口

真模型 A/B 注入不进（见 1），于是用合成负载代替：结构真实（24 层 GQA + pre-norm + SwiGLU +
512 token KV）、尺寸缩小（1.08B，fp16 2.16 GB）、权重随机，同一份 decode 逻辑只把三个算子换成融合实现。
它回答「算子提速能翻译成每 token 省多少」，**不是 Qwen3.5-4B 的端到端结果**。
回填规则：只填 `results/e2e_base/*.csv`，必须注明卡型 / 精度 / 并发 / 输出长度 / 服务端版本。

## 三、缺的图，以及替代材料

有三张图拿不到，原因分别是 CUPTI 计数器权限、nsys 的 kernel 时间线、跨环境注入。

| 图 | 状态 | 替代材料 |
|---|---|---|
| `docs/img/nsys_before_after.png` | `N/A` | `results/launch_counts.csv`（launch 次数 7.4/9.9/2.2 → 1.2/1.6/1.1） |
| `docs/img/ncu_sol.png` | `N/A` | `-Xptxas -v` 的寄存器数（V1=40 / V5=168 / V7=185）+ SMEM 吞吐物理上限 |
| `docs/img/ncu_bank_conflict.png` | `N/A` | SMEM 吞吐实测（V3 4.12 TB/s = 71%，V5 2.66 = 46%）反推 bank 压力 |
| `docs/img/graph_capture_log.png` | `N/A` | 无替代：集成未在 vLLM 内验证，结论标「代码就绪、未验证」 |

截图纪律（云卡补齐时适用）：对比图必须同 GPU、同形状、同 warmup、同缩放；缺一项就不算证据。

## 四、跨表引用纪律

1. **跨轮不直接比**：每张表只放同一轮的行；V1 跨轮浮动 15%，cuBLAS 在 5559–7358 之间摆。
2. **跨表带分母**：135 GB/s 是「权重 ÷ TPOT」，11 GB/s 是「通信字节 ÷ 通信时间」，
   两者不同分母，见主 README 的「跨仓库口径对照」。
3. **`__FILL__` 不是占位符**：它是「未实测」的显式声明，不允许用估算值替换。
