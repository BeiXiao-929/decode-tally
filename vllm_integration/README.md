# vllm_integration —— 把算子挂进 vLLM V1 而不改上游源码

## 定位

算子写对 ≠ 能上线。这一层要证明的是：**同一个算子，在 vLLM V1 的
CUDA Graph 捕获与 replay 下，输出与原生实现一致，且不引入 graph break。**

这是整个仓库风险最高的一段，也是最能体现工程能力的部分——因为失败模式
几乎都来自框架层的隐式约定（指针固化、主机同步、动态 shape），而不是算法。

## 文件职责

| 文件 | 职责 | 依赖 |
|---|---|---|
| `register_ops.py` | `torch.library.custom_op` 注册 4 个 op + fake/meta + autograd | triton_ops |
| `monkey_patch.py` | 替换 `RMSNorm.forward` / `SiluAndMul.forward`，可 restore | register_ops |
| `test_logits.py` | 三层一致性中的前两层：op 数值、top-20 logprobs、贪心 32 token | register_ops |
| `test_cuda_graph.py` | 五类失败模式的「坏写法 vs 好写法」对照实验 | triton |

依赖方向：`monkey_patch → register_ops → triton_ops`，本目录不依赖 benchmarks。

## 插入点与优先级

| 插入位置 | 对应类/方法 | 收益来源 | 优先级 | 本仓库状态 |
|---|---|---|---|---|
| Norm 层 | `RMSNorm.forward(x, residual)` | 每层 2 次调用，7B 共 56 次/step | 首选 | patch 代码就绪，**未执行** |
| MLP 激活 | `SiluAndMul.forward(gate_up)` | 每层 1 次，张量最大 | 第二 | patch 代码就绪，**未执行** |
| RoPE | `RotaryEmbedding.forward` | 每层 1 次 | 第三 | 只给方案（签名随版本变） |
| runner 层 | `gpu_model_runner` 前后处理 | **图外，不进 graph** | 不做 | — |

> ⚠️ **本目录的真实状态：代码完整，但一次都没在 vLLM 进程里跑过。**
> 原计划用 `python -m vllm_integration.serve` 起一个挂了 patch 的服务，但实测的服务端
> 是 **vLLM 0.34.0、跑在 WSL 之外的独立环境**（本机 `import vllm` 失败），
> monkey patch 无法注入到那个进程；本机另装 0.34.0 又需要 torch ≥ 2.8，
> 会摧毁现有 torch 2.4.1 + triton 3.0.0 的已实测环境。
> 因此这里能交付的是：**注册与 patch 的正确写法、五类 CUDA Graph 失败模式的分析、
> 以及明确的验证步骤**——不是"已经上线跑通"。云单卡上按第 5 节走一遍即可补齐。

runner 层那一行必须写进报告：在那里的任何优化都拿不到 graph 收益，
只剩 launch 开销，评估时会被直接看穿。

## 一键命令

```bash
# 1) 接口自检（不需要 vLLM）
python -m vllm_integration.register_ops --check
pytest vllm_integration/test_logits.py -q -k "op or fake"

# 2) 挂载自检（需要 vLLM）
python -m vllm_integration.monkey_patch --dry-run
python -m vllm_integration.monkey_patch          # 实际 patch（仅本进程有效）

# 3) 端到端一致性（需要权重）
export MODEL_PATH=/models/Qwen2.5-7B-Instruct
pytest vllm_integration/test_logits.py -q -m vllm

# 4) CUDA Graph 五类失败模式
python -m vllm_integration.test_cuda_graph
python -m vllm_integration.test_cuda_graph --mode 3
```

## 五类失败模式（详见 `test_cuda_graph.py` 的注释与断言）

| # | 现象 | 根因 | 对策 |
|---|---|---|---|
| 1 | capture 阶段报错或卡住 | Triton 首次 launch 要编译，产生主机同步 | capture 前用真实 shape 预热所有分支 |
| 2 | 捕获成功但 replay 结果错乱 | 不同 N 触发不同编译产物，grid/指针被固化 | kernel 内 mask 处理边界 + 按 batch 分桶 |
| 3 | `operation not permitted during capture` | 代码里有 `.item()`、D2H 拷贝、非确定性分配 | 去掉数据依赖的主机读取 |
| 4 | replay 读到旧地址 | 图内分配的新显存地址被写死 | 所有 workspace 在 capture 前分配为静态张量 |
| 5 | 数值对但下一步读到旧值 | 图输出与调用方持有的不是同一块 | 输出由调用方传入（in-place 写回） |

排查顺序也是 1→5：先确认预热，再看 shape，再看同步，最后看指针。
**这五类是设计推演（依据 vLLM V1 的 graph 捕获约定），不是本机实测记录**——
`test_cuda_graph.py` 按「坏写法 vs 好写法」为每类写了对照实验，但需要能注入 patch 的
环境才能跑（见上面的 ⚠️）。行业经验里最常见的是 1 和 3，最容易误判为「算子写错了」的是 5。

## 证据：为什么现在是空的

```
docs/img/logits_diff.png             N/A: 服务端 vLLM 0.34.0 在 WSL 之外，patch 无法注入，故无 graph 内日志与 logits 对比
docs/img/graph_capture_log.txt       N/A: 服务端 vLLM 0.34.0 在 WSL 之外，patch 无法注入，故无 graph 内日志与 logits 对比
docs/img/mode_failures_table.png     N/A: 服务端 vLLM 0.34.0 在 WSL 之外，patch 无法注入，故无 graph 内日志与 logits 对比
```

日志必须包含：`enforce_eager=False`、capture 的 batch size 列表、
以及「无 graph break」的证据。只贴一句「跑通了」不算证据。

## 边界与反例（写进报告，避免被追问崩）

- **只在 PyTorch 层验证过算子数值**（`pytest vllm_integration/test_logits.py -k "op or fake"`）。
  面向 vLLM 0.6.3.post1 的接口（`RMSNorm.forward` / `SiluAndMul.forward` 的签名与
  packed 布局）写了 patch，**但没有在 vLLM 进程里执行过一次**。换版本或换模型
  （尤其 MLA、滑动窗口注意力）必须重新核对 signature。
- **RoPE 没有自动挂载**。各版本 `RotaryEmbedding.forward` 签名差异大（是否传
  offsets、cos/sin 是否已 gather），自动 patch 的风险高于收益，方案写在
  `patch_rope_documented()` 里。
- **autograd 未实现**，只支持推理。vLLM 场景不需要，但 `register_autograd`
  必须显式注册并报错，否则会在需要梯度时静默返回 None。
- **反例**：如果算子只在 eager 下测过就宣称「可上线」，那么 B=32 压测时
  graph replay 会让结果错乱——模式 2 就是这个反例的最小复现。这是**设计级反例**：
  用例已写好、尚未在 vLLM 里执行，写在这里是为了让「先 eager 后 graph」成为流程，
  而不是一句口号。
