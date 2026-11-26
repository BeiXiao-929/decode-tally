# Roofline 与 Decode 理论下界

> 这份文档是整份仓库的「坐标原点」。所有优化都在回答同一个问题：
> **实测 TPOT 距离物理下界还有多远，我把它推近了多少。**
> 未实测的数字一律 `__FILL__`。

## 1. 为什么 Decode 是 memory-bound

设模型参数量 `P`，权重精度 2 字节（FP16）：

- 每生成 1 个 token 要把**全部权重**读一遍：字节数 ≈ `2P`
- 计算量 ≈ `2P` FLOPs（每参数一次乘加）
- 算术强度 `I = FLOPs / Bytes ≈ 1 FLOP/Byte`

而 GPU 的 Roofline 拐点：

```
I* = 峰值算力 / 峰值带宽
```

本机 RTX 4060 Laptop：`11.6e12 / 272e9 ≈ 42.7 FLOP/Byte`。

（参考：RTX 4090 是 `330e12 / 1.008e12 ≈ 327`。拐点的绝对位置随卡变 7.7 倍，
但「decode 的 I≈1 远在拐点左侧」这个结论方向不变。）

`I ≈ 1` 距本机拐点 42.7 约 **1.6 个数量级** → 性能完全由带宽决定，算力利用率必然 < 3%。
**所以 Decode 优化不谈 FLOPS，只谈有效带宽。**

## 2. 理论 TPOT 下界

```
TPOT_bound = 权重字节 / 有效带宽
           + KV 读取字节 / 有效带宽
           + 固定开销（launch、采样、调度）
```

其中：

| 项 | 公式 | 说明 |
|---|---|---|
| 权重字节 | `2P`（FP16）/ `0.5P`（AWQ 4bit）/ `1P`（FP8） | 每 token 全量读一次 |
| KV 读取字节 | `batch × ctx_len × 2 × L × H_kv × D × dtype_bytes` | GQA 时 `H_kv` 远小于 `H` |
| 固定开销 | `kernel 数 × 单次发射开销 + 采样` | 用 microbenchmark 实测，不引用二手数字 |

参考量级（设计文档给的坐标系，非本项目实测）：7B/FP16 权重约 14 GB，
在 1.0 TB/s 的卡上理论下界 ≈ 14 ms/token；实测通常 20–25 ms，
对应有效带宽利用率 60%–70%。**这个 60%–70% 就是我们要往上推的比例。**

## 3. 可直接运行的下界计算（改参数即可）

```python
# 只依赖标准库，可粘到任何地方跑；结果用于填下表
def tpot_bound_ms(params_b: float, weight_bytes: float, bw_gbps: float,
                  batch: int, ctx: int, n_layers: int, kv_heads: int,
                  head_dim: int, kv_dtype_bytes: int = 2,
                  fixed_ms: float = 0.0) -> dict:
    w_bytes = params_b * 1e9 * weight_bytes
    kv_bytes = batch * ctx * 2 * n_layers * kv_heads * head_dim * kv_dtype_bytes
    w_ms = w_bytes / (bw_gbps * 1e9) * 1e3
    kv_ms = kv_bytes / (bw_gbps * 1e9) * 1e3
    return {"weight_ms": w_ms, "kv_ms": kv_ms,
            "total_ms": w_ms + kv_ms + fixed_ms,
            "arith_intensity": 2.0 / weight_bytes}

# 例：7B / FP16 / 1008 GB/s / B=1 / ctx=2048 / 28 层 / 4 个 KV 头 / D=128
print(tpot_bound_ms(7.0, 2, 1008, 1, 2048, 28, 4, 128))
```

## 4. 理论下界 vs 实测

理论下界 = `(权重字节 + KV 字节) / 有效带宽`，本机有效带宽按 231 GB/s（峰值 272 的 85%）。

| 模型 | 精度 | batch | ctx | 权重 ms | KV ms | 理论下界 ms | 实测 TPOT ms | 折扣率 | 有效带宽 GB/s | 带宽利用率 |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-4B | AWQ-4bit | 1 | 128 | 9.96 | 0.02 | 9.98 | **17.0** | **59%** | **135** | **50%** |
| Qwen2.5-7B | FP16 | 1 | 2048 | 65.9 | 0.50 | 66.4 | `N/A` | — | — | — |
| Qwen2.5-7B | FP16 | 8 | 2048 | 65.9 | 4.0 | 69.9 | `N/A` | — | — | — |
| Qwen2.5-7B | FP16 | 32 | 8192 | 65.9 | 65.1 | 131.0 | `N/A` | — | — | — |
| Llama-3-8B | FP16 | 1 | 2048 | 69.5 | 1.2 | 70.7 | `N/A` | — | — | — |

`N/A` 的原因只有一条：**8 GB 显存装不下 7B/8B 的 fp16 权重（15.2–16.1 GB）**，
本机无法产生实测值，理论列仍可算。云单卡上一次即可补齐。

**唯一实测行的解读**：4B AWQ 权重约 2.3 GB（≈4B × 4.6 bit，含分组缩放），
理论 9.98 ms、实测 17.0 ms ⇒ 折扣率 59%，有效带宽 135 GB/s = 峰值的 50%。
这个 50% 与 `benchmarks/synth_decode.py` 里"融合实现 158 GB/s / 峰值 58%"同量级，
说明 **decode 确实被带宽卡住**，剩下的 40% 缺口来自反量化开销与 kernel 之间的空隙。

- 折扣率 = 理论 / 实测（越接近 1 越贴近物理极限）
- 有效带宽 = (权重字节 + KV 字节) / 实测时间
- **误差预算：理论与实测偏差 < 20% 才算模型可用** —— 本机这一行差 41%，**不满足**，
  原因是本机未锁频且 vLLM 服务在 WSL 之外，无法排除调度与反量化的干扰；记录在此，
  不修饰。

## 5. 融合算子的收益上界（动手前先算账）

### 5.1 Fused Residual Add + RMSNorm

单位：元素个数 `E = batch × hidden`（Decode 时 batch = token 数）

| 实现 | 读 | 写 | 合计 | 说明 |
|---|---|---|---|---|
| PyTorch 串联 | x, residual, residual(再读) | residual, y | 5E | 与真实框架 kernel 序列一致 |
| Triton 融合 | x, residual | residual, y | 4E | 一次读写完成 |
| 理论降幅 | — | — | 20% | **严格 HBM 口径** |
| 设计文档口径 | 含 weight 按行重复读 | — | 6E → 4E = 33% | 见 triton_ops/README 的说明 |

实测通常落在 20%–28%（差额来自 launch 与尾块）。验收以 20% 为下限。

### 5.2 Fused SwiGLU

| 实现 | 读 | 写 | 合计 |
|---|---|---|---|
| 分离（silu + mul） | gate, up, silu | silu, out | 5E |
| 融合 | gate, up | out | 3E |
| 理论降幅 | — | — | 40% |

这解释了为什么 FFN 越大、SwiGLU 融合越值：`E = batch × ffn`，
`ffn=18944` 的绝对节省是 `ffn=11008` 的 1.7 倍。

### 5.3 换算成 TPOT 的贡献

```
每 token 节省时间 = Σ_ops (E_op × 节省字节比例) / 有效带宽 + Δkernel 数 × 发射开销
```

对 7B：28 层 × (2 次 add_rmsnorm + 1 次 swiglu + 1 次 rope)。
把每层节省相加得到单 token 节省，再除以 batch 得到 TPOT 降幅。

**这张表必须先算出来再写代码**：如果算出的上界只有 3%，就不值得投两周。

## 6. 与实测对账（N=128，带宽维度）

这一节只对"访存"这一项做账：理论节省 = Δ字节 ÷ 231 GB/s，与实测总节省比。
差额不是误差，是**发射项**与**效率损失**，两者都能指出来。

| 算子 | Δ字节 | 理论节省（纯带宽） | 实测总节省 | 达成率 | 差额归因 |
|---|---|---|---|---|---|
| add_rmsnorm | 1.05 MB (5E→4E) | 4.5 µs | 32.8 µs | 14% | 发射项主导（7.4→1.2），带宽只解释 14% |
| rope | 1.84 MB (4E→2E) | 8.0 µs | 40.9 µs | 19% | 同上；另含 3 次 `cat` 的拷贝 kernel 消失 |
| swiglu 18944 | 9.70 MB (5E→3E) | **42.0 µs** | **22.0 µs** | **52%** | **理论超过实测**：融合后带宽效率从 244 掉到 188 GB/s（−23%），吃掉了近一半理论收益 |
| 合计 | — | 54.5 µs | 95.7 µs | 57% | — |

**swiglu 这一行是全项目最有价值的负结果**：它本该省 42 µs，实际只省 22 µs，
差额正好等于"标量 load 相对 float4 向量化的效率损失"。这条直接量化了 V6 的收益空间，
也让"为什么收益低于字节比"有了数字，而不是一句"实现还不够好"。

## 7. Roofline 图

```
scripts: benchmarks/plot.py       图: 未生成（需在有 matplotlib 的环境跑一次）
```

三个算子的算术强度（N=128，fp16）：

| 算子 | FLOPs | 字节 | AI (FLOP/B) | 相对拐点 42.7 |
|---|---|---|---|---|
| add_rmsnorm（融合） | ≈ 5×N×h | 4E | **0.63** | 低 68 倍 |
| rope（融合） | ≈ 6×N×h | 2E | **1.50** | 低 28 倍 |
| swiglu（融合） | ≈ 5×N×h | 3E | **0.83** | 低 51 倍 |

**三个点全部落在带宽斜线的最左端**（AI < 2 对 42.7），这就是"优化访存与发射、
而不是优化算力"的直接证据；也解释了为什么张量核心、TF32 这条路线对 decode
的这三个算子完全没有意义。

出图要求（`benchmarks/plot.py`）：
- 横轴算术强度（log），纵轴性能（log），画出带宽斜线与算力平台线，标出拐点 I*
- 标出三个融合算子、V1/V8 SGEMM、cuBLAS 的点位
- 图注写明：SGEMM 的**理想** AI 很高（1024³ 约 170 FLOP/B，在拐点右侧），但 V1 的
  **实际**性能只有峰值 5%，这个落差正是"roofline 画不出实现效率"的经典反例
