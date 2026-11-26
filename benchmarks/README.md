# benchmarks —— 压测矩阵与出图

## 定位

这里不产生优化，只产生**可比较的数字**。三个脚本分别回答：

| 脚本 | 回答什么 | 依赖 |
|---|---|---|
| `baseline_matrix.py` | 优化前的基线宽表（模型×精度×batch×输入长度） | vLLM + 权重 |
| `serve_bench.py` | 真实 HTTP 服务下，并发/前缀缓存变化时收益如何衰减 | 已起服务 **且 vLLM 装在同一环境** |
| `http_bench.py` | 同上，但纯 stdlib + 流式 SSE，**只依赖 `/v1/chat/completions`** | 已起服务（服务在别的环境也能测） |
| `synth_decode.py` | 合成 decode 负载：同一份 decode 逻辑换算法，算「每 token 省多少 ms」 | 一块能放下 2.16 GB 的卡 |
| `plot.py` | 把 CSV 变成能贴进报告的图，且知道数据来源 | 任意 CSV |

> `serve_bench.py` 与 `http_bench.py` 的分工：前者走 `vllm bench serve`，能拿到 vLLM
> 自己的统计口径（含 prefix cache 命中率）；后者不依赖 vLLM CLI，在「服务跑在
> 容器/另一台机器、本机只有客户端」时用。两者输出的 CSV 列名一致，可混用。

依赖方向：`benchmarks → vllm_integration → triton_ops`，`benchmarks` 不允许被下层 import。

## 一键命令

```bash
# 基线宽表（先跑这个，否则后面所有收益都没有分母）
export MODEL_PATH=/models/Qwen2.5-7B-Instruct
python -m benchmarks.baseline_matrix --batches 1,8,32 --input-lens 128,2048,8192

# 服务层（另开终端起服务，且必须显式声明 enforce_eager 状态）
vllm serve $MODEL_PATH --dtype float16 --max-model-len 8192 --disable-log-stats
python -m benchmarks.serve_bench --model Qwen2.5-7B-Instruct --concurrency 1,8,32

# 出图
python -m benchmarks.plot
```

## 基线矩阵（占位，实测回填）

| 模型 | 精度 | batch | 输入长度 | 吞吐 tok/s | TPOT ms | TTFT ms | 显存峰值 GB |
|---|---|---|---|---|---|---|---|
| 模型 | 精度 | batch | ctx | TPOT ms | tok/s | TTFT ms | 显存峰值 GB |
|---|---|---|---|---|---|---|---|
| Qwen3.5-4B | AWQ-4bit | 1 | ~128 | **16.97** | **58.2** | **72** | 未采（无 Prometheus 拉取） |
| Qwen3.5-4B | AWQ-4bit | 8 | ~128 | 15.89 | 58.9 | 14785（排队） | 同上 |
| Qwen3.5-4B | AWQ-4bit | 16 | ~128 | 16.90 | 57.2 | 33469（排队） | 同上 |
| Qwen2.5-7B / Llama-3-8B | FP16 | — | — | `N/A` | `N/A` | `N/A` | `N/A` |

> **7B / 8B 的 fp16 权重是 15.2–16.1 GB，本机 8 GB 显存装不下**，整组标 `N/A`，
> 不是没跑。云单卡上一次即可补齐。
> 4B AWQ 这三行的 **TTFT 不是首 token 延迟，而是排队时间**——服务端单流串行
> （吞吐恒定 57–59 tok/s），并发行测不到批处理效应。
> 显存峰值需要从 vLLM 的 Prometheus 指标拉取（`vllm:gpu_cache_usage_perc`），
> 当前未采集。

## 测量纪律（不做这几条，数字直接作废）

1. `enforce_eager` 状态必须落进 CSV 的同一列——eager 与 graph 混测比不测更糟。
2. `enable_prefix_caching=False` 跑基线；开命中率实验时单独一列标注。
3. 输出长度固定 128，`ignore_eos=True`，否则 TPOT 分母不一致。
4. 输入长度用 `prompt_token_ids` 精确控制，不用文本反推。
5. 每组至少两次，差异 > 5% 就查频率与显存状态，别急着写结论。

## 图的判读（写进报告，别只贴图）

- `fig_ops.png`：加速比随 N 上升而下降 → 正确，因为权重读取被摊薄、KV 读取占比上升。
  若某算子曲线反向，先查是不是 L2 命中导致的（小 N 时中间张量还在 L2 里，
  「省访存」的收益被缓存吃掉了）。
- `fig_serve.png`：TPOT 随并发上升、吞吐饱和，是排队而非算子的锅；
  收益曲线要在**同并发**下对比前后，不能拿 B=1 的收益去说明 B=32。
- `fig_gemm.png`：`ratio_to_cublas` 的验收线是 60%。低于 60% 时先看 V6/V7 的
  ncu 面板，而不是继续调 tile 参数。

## 已知坑

- `vllm bench serve` 在 0.6.x 的早期小版本叫 `benchmark_serving.py`，命令不同；
  脚本会先检查 CLI，不可用时打印手工命令而不是静默失败。
- TPOT 的 metrics 字段名随版本变化，取不到就写 `__FILL__`。**不要用总时长反推**。
- 出图脚本把 `__FILL__` 转成 NaN 后断线；如果图上出现断点，说明该配置还没测。
