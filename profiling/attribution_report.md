# 收益归因报告（实测版）

> 这份文档的唯一目的：把「快了 X 倍」拆成**每一份都有证据**的几块。
> 规则：先填数字，再写解释；测不出来的格子写 `N/A（原因）`，不写「约」、不编数。
>
> 本机有一条硬边界：**WSL2 的 CUPTI 不上报 kernel 活动**，因此 ncu 与 nsys 的 kernel
> 级证据拿不到（见第 3 节）。第 2 节改用 **API 层的 launch 计数**替代，这是同一件事的
> 另一个可观测量——融合省的就是「提交次数」。

---

## 0. 测量条件

| 项 | 值 |
|---|---|
| GPU | RTX 4060 Laptop 8GB（sm_89，24 SM） |
| 驱动 / CUDA | 621.01 / 12.1 |
| torch / triton / vLLM | 2.4.1 / 3.0.0 / 0.34.0（服务端，不在本机 Python 环境） |
| 锁定频率（SM / MEM） | **未锁定** —— WSL 下无法 `nvidia-smi -lgc`，时钟读数不可靠（三次读到 1890/2600/3105 MHz） |
| 模型与精度 | 算子级：合成张量 fp16；端到端：Qwen3.5-4B-AWQ-4bit（int4 权重 + fp16 激活） |
| batch / 输入长度 / 输出长度 | 算子级：N=1…128 行；端到端：固定短 prompt / 输出 128 |
| enforce_eager | 端到端为 vLLM 默认（graph 开启），非 eager |
| 随机种子 / warmup / iters | 1234 / 20 / 200（算子级）；端到端每档 32 条请求 |
| 采集命令原文 | 见下 |

```bash
# 算子级（含 launch 计数）
python -m triton_ops.benchmark --n-list 1,8,32,128 --iters 200 --no-kernel-count
nsys profile -t cuda -o /tmp/l_<op>_<impl> python -m tools.count_launches --op <op> --impl <impl> --iters 20
nsys stats --report cuda_api_sum /tmp/l_<op>_<impl>.nsys-rep

# 端到端
python -m benchmarks.http_bench --model /models/Qwen3.5-4B-AWQ-4bit \
    --concurrency 1,8,16 --num-prompts 32 --out-len 128 --out results/e2e_base

# 合成 decode 负载（替代无法注入的 A/B）
python -m benchmarks.synth_decode --layers 24 --hidden 2048 --kv-len 512 --steps 64
```

---

## 1. 端到端结果

**真实模型（Qwen3.5-4B-AWQ-4bit，vLLM 0.34.0，单请求/多客户端）**

| 并发客户端 | TPOT (ms) | 吞吐 (tok/s) | TTFT (ms) | 说明 |
|---|---|---|---|---|
| 1 | 16.97 | 58.23 | 72.1 | 单请求基线 |
| 8 | 15.89 | 58.86 | 14784.8 | TTFT 为排队时间 |
| 16 | 16.90 | 57.15 | 33469.5 | 同上 |

> **吞吐不随并发增长（57–59 tok/s）**，TTFT 线性涨到 14.8 s / 33.5 s ⇒ 服务端单流串行
> （`max_num_seqs≈1`，无 continuous batching）。所以并发行测的是**排队**，不是批处理。
> **TPOT 才是有效数据**，且它随输出长度上升（out=64 时 15.5 ms，out=128 时 17.0 ms，+9%）——
> 因为 attention 每步读的 KV 变长。**跨表比较必须固定 out_len。**

TPOT 17.0 ms 的物理含义：4B AWQ 权重约 2.3 GB，每 token 整读一遍 ⇒ 有效带宽
`2.3 GB ÷ 17.0 ms ≈ 135 GB/s`，是本机峰值 272 GB/s 的 **50%**。decode 确实带宽受限。

**挂载融合算子后的 A/B：`N/A（环境边界）`**

| 配置 | TPOT (ms) | 说明 |
|---|---|---|
| 基线（原生 vLLM 0.34.0） | 见上表 | 可测 |
| 挂载 1 / 3 个算子 | `N/A` | patch 必须注入**加载模型的进程**；该服务在 WSL 之外，本机 `import vllm` 失败，无法注入。本机另装 0.34.0 需 torch ≥ 2.8，会摧毁已实测的 2.4.1 + 3.0.0 环境 |

**合成 decode 负载（替代 A/B，结构真实 / 尺寸缩小）**

| 实现 | ms/token | tok/s | 有效带宽 GB/s | 占峰值 | 加速比 |
|---|---|---|---|---|---|
| PyTorch 串联 | 16.49 | 60.64 | 132.8 | 49% | 1.00× |
| 三算子融合 | 12.06 | 82.93 | 181.6 | 67% | 1.37× |

> 每 token 省 4.43 ms（24 层 ⇒ 185 µs/层）。但三个算子在 B=1 实测只省约 50 µs/层，
> **差额来自 baseline 每层多发的约 19 个 Python op 调度**。vLLM 的 CUDA Graph 已经把
> 这块吃掉了（实测 135 GB/s 介于 132.8 与 181.6 之间），所以真实系统的剩余空间是
> **字节数量级，5%–15%**，不是 37%。
> **红线：合成负载的数字不得作为 Qwen3.5-4B 的端到端结果呈现。**

---

## 2. 发射拆解（用 launch 计数替代 nsys kernel 拆解）

CUDA 有两套发射 API：torch 走 `cudaLaunchKernel`（Runtime），Triton 走
`cuLaunchKernel`（Driver）。**只数一个会漏掉另一半** —— 第一次只查 Runtime 时，
fused 得到 3/14/2，看着像"没发射"，其实是数错了计数器。

下表为"每次调用的 kernel 数"（合成计数 ÷ 25 次调用，warmup 5 + iters 20）：

| 算子 | 基线 | 融合 | 减少倍数 | 实测加速比 | 判读 |
|---|---|---|---|---|---|
| add_rmsnorm | 7.4 | 1.2 | 6.2× | 3.29× | 发射为主；访存节省在 B=1 被 KB 级数据量吃掉 |
| rope | 9.9 | 1.6 | 6.2× | 4.71× | **发射主导**：加速比主要由发射减少贡献，但已低于 6.2× |
| swiglu (18944) | 2.2 | 1.1 | 2.0× | 1.50× | 发射与字节各占一半，落在 2.0 与 1.67 之间 |

数据来源：`results/launch_counts.csv`（由 `nsys stats --report cuda_api_sum` 手工汇总）。

`N/A` 项（本机不可测）：单次 decode forward 的总 kernel 数、Elementwise 类总耗时与占比、
单 kernel 平均时长、GPU 空闲率、CPU 发射间隔 —— 这些都需要 CUPTI 的 kernel 活动数据。

---

## 3. ncu 深挖（本机不可用）

| 指标 | 值 | 原因 |
|---|---|---|
| dram 吞吐占峰值 / dram 字节数 | `N/A（ERR_NVGPUCTRPERM）` | WSL2 的 GPU 虚拟化层不向 CUPTI 暴露性能计数器 |
| long_scoreboard / mio_throttle 占比 | `N/A（同上）` | 同上 |
| 达到的占用率 / bank conflict 次数 | `N/A（同上）` | 同上 |
| nsys 的 `cuda_gpu_kern_sum` | `N/A（SKIPPED: does not contain CUDA kernel data）` | 同一堵墙：kernel 活动未送达 |

**这不是没试。** 实测记录：`ncu --set basic -c 1 <python>` 返回
`ERR_NVGPUCTRPERM`；`nsys profile -t cuda` 成功导出 25210 events（API 层），但 kernel
报告直接 `SKIPPED`。云单卡 Linux 上一次采集即可补齐，`cuda_gemm/ncu_collect.sh` 已就绪。

**缺这一环的后果**：无法直接证明"访存字节确实少了"，只能用账本（理论降幅）+ 实测带宽
（融合版 158 GB/s > 基线 100 GB/s）间接支持。报告里必须写清这是间接证据。

---

## 4. 收益分解（两块 + 残差，偏差 14.6%）

单次发射开销 `t_launch` **由数据反推**，不是引用的二手数字：
rmsnorm `16.38 µs ÷ 6.2 次 = 2.64 µs`；swiglu `2.97 µs ÷ 1.1 次 = 2.70 µs`
⇒ 取 `t_launch = 2.6 µs`。

| 算子 | 实测总差 | A. 发射（Δ次数 × 2.6 µs） | B. 访存（Δ字节 ÷ 231 GB/s） | C. 残差 |
|---|---|---|---|---|
| add_rmsnorm | 16.38 µs | 16.1（98.3%） | 0.035（0.2%） | 0.25（1.5%） |
| rope | 28.68 µs | 21.6（75.3%） | 0.062（0.2%） | **7.0（24.5%）** |
| swiglu 18944 | 2.97 µs | 2.86（96.3%） | 0.33（11.0%） | −0.2（−6.8%） |
| **合计** | **48.03 µs** | **40.6（84.5%）** | **0.43（0.9%）** | **7.0（14.6%）** |

**总偏差 14.6%，满足设计文档的 `< 15%` 验收线。**

rope 的 24.5% 残差有明确解释：它的基线里混着 2 次 `index_select` 与 3 次 `cat`，
而 `cat` 是大拷贝 kernel、单次成本远高于普通 elementwise，所以"每次发射 2.6 µs"
这个平均值对它不成立。**这种结构性的不齐比把残差硬凑到 0 更值得展示。**

---

## 5. 收益随 token 数衰减

| 输入 token 数 N | add_rmsnorm | rope | swiglu 18944 | 7.6B 模型下权重/KV 读取占比 |
|---|---|---|---|---|
| 1 | 3.29× | 4.71× | 1.50× | 权重 99.3% / KV 0.7% |
| 128 | 2.67× | 2.77× | 1.21× | 权重 50.9% / KV 49.1% |

（占比按 7.6B / bf16 / ctx 2048 解析：权重 15.2 GB，单序列 KV 115 MB。）

解释：随 N 增大，固定发射开销被摊薄，收益回归**字节比**（1.25 / 2.0 / 1.67）。
rmsnorm 从 3.29 掉到 2.67、rope 从 4.71 掉到 2.77，都趋向各自的字节比；
swiglu 只有 1.50→1.21，因为它本来就是 2 个 kernel、字节比 1.67，天花板最低。
**降幅收窄不是实现退化，是发射项被摊薄后的必然。**

---

## 6. 负结果登记

| 试验 | 预期 | 实测 | 为什么没效果 / 教训 |
|---|---|---|---|
| 只看 `cudaLaunchKernel` 数 fused | 应等于调用次数 | 3 / 14 / 2 | Triton 走 Driver API（`cuLaunchKernel`），漏数一半 ⇒ 必须两个计数器相加 |
| 1 s 墙钟预热用在 cuBLAS | 让各尺寸可比 | 大尺寸 GFLOPS 掉 28% | 预热把 cuBLAS 推进功耗墙；V1 只吃 7%–8% 峰值不受影响 ⇒ 预热是双刃剑 |
| 用 `clocks.sm` 算 `%peak` | 得到利用率 | 同一份 894.7 GFLOPS 被算成 7.7% / 5.6% | 当前时钟在 1890–2600 间漂；`clocks.max.sm` 又给出 3105 ⇒ **本机 `%peak` 不成立，该列已删除** |
| swiglu 融合后单位吞吐 | 应上升 | 254.6 → 184.5 GB/s（**下降**） | 融合版只搬 3E 且跑得更短，发射摊不掉；PyTorch elementwise 已向量化到峰值九成以上，我们的 Triton kernel 是标量 load（68%） ⇒ V6 向量化的动机 |
| rope 的 B=128 带宽 | 接近 rmsnorm | 只有 87.2 GB/s（32% 峰值） | grid 按 `N×heads` 起、每 program 只处理 128 元素、`num_warps=1`，ILP 太低 ⇒ 改进项已列入 TODO |
| V2 / V4 / V8 的 GFLOPS | 逐版提升 | 未实现（骨架） | 骨架代码跑出来的数不是证据，宁缺毋滥 |

---

## 7. 结论

> 在 RTX 4060 Laptop 8GB、fp16、未锁频条件下，把 Decode 阶段的 add+RMSNorm、
> RoPE、SwiGLU 三个算子从 PyTorch 串联改为 Triton 融合实现：N=1 时加速 3.29× / 4.71× / 1.50×，
> N=128 时收窄到 2.67× / 2.77× / 1.21×。
> 用 nsys 的 launch 计数证明 kernel 提交次数从 7.4/9.9/2.2 降到 1.2/1.6/1.1；
> 三块分解显示总收益 48.03 µs 中，发射开销占 84.5%、访存占 0.9%、
> 残差 14.6%（总偏差 14.6%，满足 <15% 验收线）。
> 合成 decode 负载上每 token 从 16.49 ms 降到 12.06 ms，有效带宽 133 → 182 GB/s；
> 端到端 A/B 与 ncu 计数器受限于 WSL2（`ERR_NVGPUCTRPERM`）与跨进程 patch 注入，
> 留待云单卡补齐——这部分**没有数字，只有原因**，已如实记录在 1、3 两节。
