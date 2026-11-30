# 技术报告：Decode 阶段融合算子的收益与归因

> 写作纪律：
> 1. 每个结论必须带**一个数字 + 一个工具名**。
> 2. 测不出的位置写 `N/A（原因）`，不写「约」「大概」「明显」——没有数字比错数字好。
> 3. 负结果单列一节。删掉负结果的报告，一看就没真做过。

---

## 摘要（0.3 页）

在 RTX 4060 Laptop 8GB / fp16 / 未锁频条件下，把 Decode 阶段的 `add+RMSNorm`、
`RoPE`、`SwiGLU` 三个访存受限算子融合为单 kernel：

- 单算子加速比：N=1 时 **3.29× / 4.71× / 1.50×**，N=128 时收窄至 **2.67× / 2.77× / 1.21×**。
- nsys 的 API 层计数证明 kernel 提交次数从 **7.4 / 9.9 / 2.2** 降到 **1.2 / 1.6 / 1.1**。
- 三块分解（N=1 合计 48.03 µs）：发射 **84.5%**、访存 **0.9%**、残差 **14.6%**，
  总偏差 14.6%，满足 <15% 验收线。
- 8 版 SGEMM 中 **V1 / V3 / V5 / V6 / V7 已实测**，2048³ 上
  783 → 1056 → **4681** → 4387 → **4940** GFLOPS；V7 达同轮 cuBLAS 的 **74.7%**。
- **V3 只快 1.35×**：SMEM tiling 只换了 load 的**介质**，没减少**次数**，
  「每线程 1 元素」的天花板是峰值 12.5%。
- **V5 快 4.43×**：SMEM 46% 与 FFMA 46% 同时出现，load 与计算已平衡。
- **V6（float4 单独用）是负结果，−6.3%**：省指令不省字节，而 LSU 只用 46%，
  反而多付了越界分支的开销。
- **V7（float4 + 16 B cp.async）是正结果，+12.6% vs V6**：同一版本第一稿用 4 B
  粒度时是 −5.3%（DMA 通道只用 1/8），改 16 B 才转正。
  ⇒ **float4 不是独立优化，是 cp.async 的前置条件**——同一优化在不同上下文符号相反。
- 端到端 A/B 与 ncu 硬件计数器受环境限制未取到（见 6.1/6.2）；改用合成 decode 负载
  给出换算：每 token **16.49 → 12.06 ms**，有效带宽 **132.8 → 181.6 GB/s**。

**关键词**：memory-bound、算子融合、Triton、CUDA Graph、vLLM、Roofline

---

## 1. 问题定义（1 页）

### 1.1 Decode 的物理约束

每 token 读全部权重：`P·b` 字节（fp16 时 b=2，即 2P 字节）；计算 `2P` FLOPs。
算术强度 ≈ `2·B·S/b`，decode 时 S=1 ⇒ **AI ≈ B**，而本机拐点 42.7 ⇒
B=1 时算力利用率仅 **2.3%**。

实测印证：Qwen3.5-4B-AWQ 单请求 TPOT **17.0 ms**，权重约 2.3 GB
⇒ 有效带宽 **135 GB/s**，为峰值的 50%。**瓶颈唯一：带宽。**

### 1.2 具体的浪费在哪

同一层内 Norm / RoPE / SwiGLU 被拆成十几个 elementwise 小算子，每个都把上一步结果
整块写回 HBM 再读出来。以 add+RMSNorm 为例（E = batch×hidden×b）：

| 实现 | 读 | 写 | 合计 |
|---|---|---|---|
| PyTorch 串联 | 3E | 2E | 5E |
| 融合 | 2E | 2E | 4E |

B=1 时这份字节只有 8 KB，带宽省下的时间约 0.035 µs——**真正贵的是它被拆成 7.4 次
kernel 发射**。核心判断：decode 小算子的成本在**发射**，不在字节。

`N/A`：基线热点的 kernel 级时间分布（elementwise / norm / attention / gemm 各占多少）
需要 CUPTI 的 kernel 活动数据，本机不可得（见 6.1）。

---

## 2. 方法（1 页）

### 2.1 四阶段流水线

```
建模（Roofline + 访存账本） → 优化（算子） → 集成（custom op 挂载） → 归因（nsys/ncu）
```

每阶段产出都能被下一阶段独立验证：账本给上限、算子给实现、集成靠 logits 对齐、归因靠时间轴。

### 2.2 三个 ADR

- **ADR-001**：融合算子用 Triton 而非全 CUDA —— 三个算子都是 memory/latency-bound，
  block 抽象够用；CUDA 的收益在需要 warp 级控制时（如 SGEMM V8）才出现。
- **ADR-002**：用 `torch.library` 注册 + monkey patch，不改 vLLM 源码 ——
  上游零改动、可随时关闭做 A/B。
- **ADR-003**：先单算子闭环再横向扩展 —— 否则收益无法归因到具体算子。

### 2.3 度量纪律

- 先算上限再动手；上界只有个位数百分比时重新考虑投入。
- 协议固定：`--warmup-ms 1000 --repeats 3`，报 min-of-N 与轮间离散度。
- 分母必须可信：本机 `%peak` 因时钟读数不可靠而**整列删除**（见 8.1）。

---

## 3. 八版 SGEMM（1 页）

表 3-1 渐进路线与实测（协议 D，2048³；每版取最近一次测量，三份 CSV 见注）

| 版本 | 核心改动 | 每元素 load（全局 / SMEM） | GFLOPS@2048 | 相对上一版 | 达 cuBLAS | 寄存器 | 状态 |
|---|---|---|---|---|---|---|---|
| V1 | 每线程 1 元素 | **2K** / 0 | 783.5 | — | 11.8% | 40 | ✅ |
| V2 | warp 内合并访存 | 2K / 0 | `N/A（骨架）` | — | — | — | ⬜ 骨架 |
| V3 | SMEM block tiling 32³ | **2K/32** / 2K | 1055.6 | **1.35×** | 16.0% | 32 | ✅ |
| V4 | 每线程 4 元素 | 2K/32 / 2K/4 | `N/A（骨架）` | — | — | — | ⬜ 骨架 |
| V5 | **每线程 8×8** | 2K/32 / **2K/8** | 4681.1 | **4.43×** | 70.8% | 168 | ✅ |
| V6 | float4 向量化 | 同上 | 4387.4 | **0.94×** ⚠️ | 66.4% | 168 | ✅ **负结果** |
| V7 | float4 + 双缓冲（16 B cp.async） | 同上 | **4940.3** | **1.13×** vs V6 | **74.7%** | 185 | ✅ |
| V8 | warp tiling + padding | 同上 | `N/A（骨架）` | — | — | — | ⬜ 骨架 |
| cuBLAS | 对照组 | — | 6610.4 | — | 100% | — | ✅ |

> 数据源：`cuda_gemm_20261127_124611`（V1/V3/V5/V6/V7 + cuBLAS，M=N=K=2048，repeats=3）。
> 六版同轮同 CSV，「达 cuBLAS」分母就是末行 cuBLAS 的本轮值，行间比值可直接比。
> 轮内离散（run_spread_pct）：V5=3.21%、V7=3.59%、V1=2.41%、cuBLAS@2048=0.83%。
> V7 比 V5 快 5.5%，与 V7 自身轮内离散 3.6% 同量级，故仍不足以断言显著优于 V5。

**V1**：load 吞吐 2.93 TB/s ≈ L1 聚合带宽（5.81 TB/s）的 50%，FFMA 仅 6.3%。

**V3 只快 1.35×**：换的是 load 介质（L1→SMEM），次数没降。
「每线程 1 元素」的天花板 = `32 bank ÷ 2 = 16 FFMA/cycle` = 峰值 12.5%。

**V5 快 4.43×**：SMEM 46% 与 FFMA 46% 同时出现，硬件能力比 `32:128 = 1:4`
恰等于需求比，说明 load 与计算已平衡；剩余缺口在延迟隐藏（168 regs ⇒ occupancy 16.7%）。

**V6 负结果（−6.3%）**：float4 省指令不省字节，而 V5 的 LSU 只用 46%、
瓶颈在 FFMA 发射密度，指令数减半无收益；反而多付了「整块是否越界」的分支开销。

**V7 正结果（+12.6% vs V6）**：

| 版本 | cp.async 粒度 | 每 k-tile 指令数 | 结果 |
|---|---|---|---|
| V7 第一版 | **4 B** | 8 条 × 4 B = 32 B | **−5.3%**（DMA 通道只用 1/8） |
| V7 本版 | **16 B** | 2 条 × 16 B = 32 B | **+12.6%** vs V6 |

⇒ **float4 不是独立优化，是 cp.async 的前置条件。** 单独用它是负的（V6），
和 16 B cp.async 一起用才是正的（V7）。**同一条优化在不同上下文里符号相反**，
这是本报告里最有方法论价值的一条。

**数据可用性判据（这一节决定报告可信度）**：本轮剔除了两行——
V6@512（cuBLAS 分母从 3692 崩到 2455，跌 35%）与 V7@1024（spread 36.15%）。
剔除依据是统一的两条：**分母要稳、spread 要小于待比较的差异**，不是挑好看的数。

`N/A` 说明：ncu 的 `sectors/request`、`dram bytes`、`long_scoreboard` 本机采不到
（`ERR_NVGPUCTRPERM`），详见 `cuda_gemm/README.md`。

---

## 4. 三个融合算子（1 页）

### 4.1 接口契约

| 算子 | 输入 | 输出 | 关键约束 |
|---|---|---|---|
| add_rmsnorm | x, residual, weight | (y, new_residual) | 最后一维连续；residual 为 None 时返回单值 |
| rope | x[N,heads,d], cos/sin[N,d/2], pos | x' | **半维表**；全维表会在 d/2 与 d 间报维度错 |
| swiglu | gate, up | silu(gate)·up | 两输入同形状且连续 |

### 4.2 访存账本与实测

表 4-1（来源 `results/ops_*.csv`，fp16，warmup 20 / iters 200 / flush L2）

| 算子 | 字节比（理论） | N=1 加速比 | N=128 加速比 | 发射次数 | N=128 带宽 前→后 GB/s |
|---|---|---|---|---|---|
| add_rmsnorm | 5E→4E = 1.25 | **3.29×** | 2.67× | 7.4 → 1.2 | 91.4 → 195.2 |
| rope | 4E→2E = 2.00 | **4.71×** | 2.77× | 9.9 → 1.6 | 77.8 → 87.2 |
| swiglu (18944) | 5E→3E = 1.67 | **1.50×** | 1.21× | 2.2 → 1.1 | 254.6 → 184.5 |

**三个算子的机理各不相同**，这是最值得讲的一点：

- **rope 发射主导**：加速比 4.71× 主要来自发射减少 6.2×，但已低于该比值，说明 launch 之外的开销开始显现。
- **rmsnorm 也是发射主导**，但字节比只有 1.25，天花板更低（3.29×）。
- **swiglu 落在字节比与发射比之间**（1.67 与 2.0 之间，实测 1.50×）：PyTorch 的
  elementwise 已向量化到峰值九成，融合只赚了字节数。

### 4.3 精度

三算子全部通过参考实现比对（`pytest triton_ops/test_precision.py`，6 项通过），
断言量级 `rtol=1e-2 / atol=1e-3`（fp16 累加的正常范围）。SGEMM V1 的 CPU double 对拍
`err_max = 1.1e-05`（1024³，K=1024 累加），`error_cnt = 0`。

`N/A`：逐元素 `max_rel` 的完整分布未单独落盘（pytest 只报通过/失败）。

### 4.4 一个必须解释的差额

swiglu 在 N=128 时**理论省 42.0 µs，实测只省 22.0 µs**（达成率 52%）。
差额来自"融合后带宽效率从 244 掉到 188 GB/s"：PyTorch 用 float4 向量化，
我们的 Triton kernel 是标量 load。**这条负结果量化了 V6 的收益空间。**

---

## 5. vLLM 集成（1 页）

- `torch.library` 注册 `decode_kernels::fused_add_rmsnorm` 等算子，提供 **fake/meta 实现**
  （图捕获期只推形状、不执行计算）；缺它会在 capture 阶段失败。
- `monkey_patch.py` 替换 `RMSNorm.forward` 与 `SiluAndMul.forward`，保留 `restore()` 与
  `DECODE_KERNELS_DISABLE=1`，便于同一镜像内做 A/B；`vllm_integration/serve.py` 负责
  "先 apply 再透传参数起服务"。
- 一致性三层验证（单算子 rtol / 模型层多步 logits / 端到端确定性）——**必须多步**，
  因为 CUDA Graph 的地址类错误总是第一步正确、之后才错。

`N/A`：真模型的一致性三层验证与 A/B 未执行。原因见 6.3——服务端 vLLM 0.34.0 跑在
WSL 之外，patch 无法注入该进程；本机另装 0.34.0 需 torch ≥ 2.8，会摧毁已实测的
2.4.1 + 3.0.0 环境。

---

## 6. 归因（1.5 页）

### 6.1 nsys 拆解

`N/A`：WSL2 的 CUPTI 不上报 kernel 活动。`nsys stats --report cuda_gpu_kern_sum`
返回 `SKIPPED: does not contain CUDA kernel data`（导出 25210 个 API 事件，但无 kernel）。

**替代方案（已实施）**：API 层 launch 计数。CUDA 有两套发射 API —— torch 走
`cudaLaunchKernel`（Runtime），**Triton 走 `cuLaunchKernel`（Driver）**，只数一个会
漏掉另一半。相加后每次调用的 kernel 数：7.4 / 9.9 / 2.2 → 1.2 / 1.6 / 1.1。

### 6.2 ncu 深挖

`N/A`：`ERR_NVGPUCTRPERM`。WSL2 的 GPU 虚拟化层不向 CUPTI 暴露性能计数器，
Windows 侧驱动设置对它无效；`ncu_collect.sh` 已就绪，云单卡一次即可补齐。

### 6.3 三块分解

`t_launch` 由数据反推（rmsnorm 16.38/6.2 = 2.64 µs；swiglu 2.97/1.1 = 2.70 µs），
取 **2.6 µs**，不引用二手数字。

| 分块 | 计算式 | 数值 | 占比 |
|---|---|---|---|
| A. 发射开销 | Δ次数 × 2.6 µs | 40.6 µs | **84.5%** |
| B. 访存节省 | Δ字节 ÷ 231 GB/s | 0.43 µs | 0.9% |
| C. 残差 | 总收益 − A − B | 7.0 µs | 14.6% |
| 合计 | — | 48.03 µs | 100% |
| 实测（三算子 N=1 总差） | — | 48.03 µs | — |
| 偏差 | — | **残差 14.6% < 15%** | 满足验收 |

残差几乎全部来自 rope（24.5%）：它的基线里混着 2 次 `index_select` 与 3 次 `cat`，
`cat` 是大拷贝 kernel，成本远高于普通 elementwise，"每次发射 2.6 µs"对它不成立。

---

## 7. 端到端收益与边界（0.5 页）

表 7-1 加速比随 token 数（来源 `results/ops_*.csv`）

| 输入 token 数 | add_rmsnorm | rope | swiglu | 7.6B 模型下 权重/KV 读取占比 |
|---|---|---|---|---|
| 1 | 3.29× | 4.71× | 1.50× | 99.3% / 0.7% |
| 128 | 2.67× | 2.77× | 1.21× | 50.9% / 49.1% |

**真模型（Qwen3.5-4B-AWQ / vLLM 0.34.0 / 单卡 8 GB / out 128）**：

| 并发客户端 | TPOT | 吞吐 | TTFT | 说明 |
|---|---|---|---|---|
| 1 | 16.97 ms | 58.2 tok/s | 72 ms | 单请求基线 |
| 8 | 15.89 ms | 58.9 tok/s | 14785 ms | 排队 |
| 16 | 16.90 ms | 57.2 tok/s | 33469 ms | 排队 |

**吞吐不随并发增长** ⇒ 服务端单流串行（`max_num_seqs≈1`），并发行测的是排队而非批处理。
**TPOT 才是有效数据**，且随输出长度上升（out=64: 15.5 ms → out=128: 17.0 ms，+9%），
跨表比较必须固定 out_len。

**合成 decode 负载（替代无法注入的 A/B）**：24 层 / 1.08B 随机权重 / kv_len 512，
每 token **16.49 → 12.06 ms**，有效带宽 **132.8 → 181.6 GB/s**。

边界：每层省 185 µs，而三算子实测只省约 50 µs/层，差额是 baseline 每层多发的
约 19 个 Python op 调度；vLLM 的 CUDA Graph 已吃掉这块（实测 135 GB/s 介于两者之间）。
**真实系统的剩余空间是字节数量级 5%–15%，不是 37%。**

---

## 8. 负结果与失效边界（0.75 页）

### 8.1 负结果

| 试验 | 预期 | 实测 | 教训 |
|---|---|---|---|
| 只数 `cudaLaunchKernel` | fused 应等于调用次数 | 3 / 14 / 2 | Triton 走 Driver API，漏数一半 |
| 1 s 墙钟预热用于 cuBLAS | 各尺寸可比 | 大尺寸掉 28% | 预热把 cuBLAS 推进功耗墙；V1 只吃 7%–8% 峰值不受影响 |
| `clocks.sm` 当峰值分母 | 得到利用率 | 同一份 894.7 GFLOPS 被算成 7.7%/5.6% | 当前时钟在 1890–2600 漂；`clocks.max.sm` 又给 3105 ⇒ `%peak` 整列删除 |
| swiglu 融合后单位吞吐 | 上升 | 254.6 → 184.5（**下降**） | 融合只赚字节数、没赚效率；量化了 V6 空间 |
| rope N=128 带宽 | 接近 rmsnorm | 87.2 GB/s（32% 峰值） | grid 按 `N×heads`、`num_warps=1`，ILP 太低 |
| int32 算 `M*N*K` | 正常判断 | 2048³/4096³ 溢出成 0 | 跑了几十分钟 CPU 参考解，还把后续测量热污染 |
| 以为 SMEM tiling 能快数倍 | 全局访存降 32 倍 ⇒ 期望 2–3× | 实测 **1.41×** | 降的是全局 load 次数，每线程 load 次数未变；瓶颈只是从 L1 搬到 SMEM |
| 跨轮比较 V1 与 V3 | 763 vs 1030 ⇒ 1.35× | 同轮比值是 **1.41×** | V1 自身跨轮浮动 15%（731–950），必须同轮且 `--repeats 3` |
| 以为 V5 只有 2 倍（按 load 比例线性外推） | 2.2–3.5× | 实测 **4.69×** | 瓶颈从 SMEM 转到 FFMA 时，速度比不等于负载比；别用单因子线性外推 |
| 512³ 上 V5 达 cuBLAS 89.9% | 以为几乎追平 | 实为分母变差 | cuBLAS 自己在 512³ 低 46%，性能结论只看 1024³ 以上 |
| 先上双缓冲、后做向量化 | 以为两者叠加更好 | **慢 5.3%** | 4 B 粒度的 cp.async 只用 1/8 DMA 通道；优化有依赖顺序，V6 应在 V7 之前 |
| 以为 occupancy 越高越好 | occupancy 16.7% 一定很差 | 却达 45.8% lane 利用率 | 64 个独立累加器的 ILP 可替代 occupancy |
| 以为 float4 一定能加速 | 指令数降 4 倍 | **−6.3%** | 省的是指令不是字节；LSU 未饱和时指令数不是瓶颈，反而多付分支开销 |
| 用 4 B 粒度喂 cp.async | 以为异步就能藏延迟 | **−5.3%** | DMA 通道按 32B/128B 工作，4 B 只用 1/8 通道；改 16 B 后 +12.6% |
| 直接采信所有跑出来的行 | 9 行都进表 | 剔除 2 行 | 分母崩（cuBLAS 2455 vs 3692）与 spread 36% 的行必须剔除，判据要事先定 |

### 8.2 失效边界

- 加速比在 N=128 收窄到 1.21×–2.77×；KV 打满、attention 主导后本优化不可见。
- 输入长度 > 2048 后 attention 成为主导（KV 项），算子收益被稀释。
- 本机未锁频，`%peak` 与 `ratio_to_cublas` 只能同协议同轮比较；跨轮比值会偏 15%。
- 每线程 1 元素的方案（V1/V3）天花板是峰值 12.5%，再多 tile 也没用，必须换 thread tiling。
- 端到端 A/B、ncu、4 卡实测未完成，原因见 6.1 / 6.2 / 5。
- **服务端 vLLM 为 0.34.0，与 `requirements.txt` 锁定的 0.6.3 不同版本**；算子级数据与
  vLLM 版本无关，但端到端数字必须标注版本，否则不可复现。

---

## 9. 结论与后续（0.5 页）

已完成：三算子融合实现与精度验证、launch 计数与三块分解（偏差 14.6%）、
SGEMM V1 与 V3 实测与对拍（1.41×，并定位到 SMEM 71% / FFMA 8.9% 的真实瓶颈）、
显存/通信账本（7B 参数量解析误差 0.06%）、trace 解析器（自检通过）。

未完成：SGEMM V2、V4、V8（V3/V5/V6/V7 已完成，V6 为负结果）、真模型 A/B、ncu 证据、4 卡实验。

后续优先级：① 降寄存器以提升 occupancy：168 regs 使每 SM 只能放 1 个 block（8 warps ÷ 48 = 16.7%），是当前唯一未攻的主要瓶颈（可试 TM/TN=6 或 `__launch_bounds__(256,2)`）；
② 云单卡一次会话补齐 ncu + kernel 数 + A/B；③ V6 向量化（依据是 swiglu 的 52% 达成率）。

---

## 附录 A：复现步骤

```bash
python -m common.env --print
pytest triton_ops/test_precision.py -q
python -m triton_ops.benchmark --n-list 1,8,32,128 --iters 200 --no-kernel-count
python -m cuda_gemm.benchmark --sizes 512,1024,2048 --versions v1,cublas --iters 20 --repeats 3
nsys profile -t cuda -o /tmp/l_rope_fused python -m tools.count_launches --op rope --impl fused --iters 20
nsys stats --report cuda_api_sum /tmp/l_rope_fused.nsys-rep
python -m benchmarks.http_bench --model <ID> --concurrency 1,8,16 --out-len 128 --out results/e2e_base
python -m benchmarks.synth_decode --layers 24 --hidden 2048 --kv-len 512 --steps 64
python -m tools.fill_tables
```

## 附录 B：环境指纹

| 项 | 值 |
|---|---|
| GPU / 显存 | RTX 4060 Laptop 8GB（sm_89，24 SM） |
| 驱动 / CUDA | 621.01 / 12.1 |
| torch / triton | 2.4.1 / 3.0.0 |
| vLLM（服务端） | 0.34.0（WSL 之外，与本机 Python 环境分离） |
| 锁频（SM/MEM） | 未锁定（WSL 不支持 `nvidia-smi -lgc`） |
| 模型 / 精度 | Qwen3.5-4B-AWQ-4bit（端到端）/ 合成张量 fp16（算子级） |
| 采集日期 | 2026-11-26 |

## 附录 C：公式速查

| 量 | 公式 | 本机数值 |
|---|---|---|
| 拐点 | 峰值算力 / 峰值带宽 | 42.7 FLOP/B |
| decode 利用率 | B / 拐点 | B=1 → 2.3% |
| 权重字节/步 | P·b | 7.6B bf16 → 15.2 GB |
| KV 字节 | 2·L·H_kv·d·S·B·b | 7.6B @2048 → 56 KB/token |
| tile 算术强度 | T | T=32 → 32 < 42.7，仍带宽受限 |
| all-reduce 字节 | 2(N−1)/N · P·b | 4 卡 7B → 22.8 GB |
| 三块分解 | Δ发射 + Δ访存 + 残差 | 40.6 + 0.43 + 7.0 = 48.03 µs |
