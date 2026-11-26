# vLLM V1 集成说明（ADR-002 的完整版）

> 结论先行：**走 custom op 注册 + monkey patch，不改上游源码。**
> 只在 custom op 覆盖不到的场景（如要改 attention 内部结构）才 patch 模型文件，
> 且两条路线放在不同分支，避免混在一起说不清收益来源。

## 1. V1 主链路与插入点

```
调度器 (scheduler)
   └─ 产出 batch 元数据（token 数、block table）
        └─ gpu_model_runner：组织输入张量、管理 KV Cache、CUDA Graph capture/replay
             └─ 模型层 forward：RMSNorm → Attention(qkv_proj/RoPE) → o_proj
                                       → RMSNorm → gate_up_proj → SiluAndMul → down_proj
                  └─ 采样器 sampler → token
```

关键事实：**CUDA Graph 的 capture 发生在 gpu_model_runner 里**，它按一组预设
batch size 分别捕获，运行时按实际 batch 选最接近的图 replay。

推论：融合算子必须位于**模型前向内部**（上图的 Norm / RoPE / act 位置）。
放在 runner 层等于在图外，收益会被 launch 开销吃掉，评估时会被直接指出。

## 2. 挂载三步

### 步骤 1：注册 custom op（`register_ops.py`）

```python
@torch.library.custom_op("decode_kernels::fused_add_rmsnorm", mutates_args=())
def fused_add_rmsnorm(x, residual, weight, eps: float) -> Tuple[Tensor, Tensor]: ...

@fused_add_rmsnorm.register_fake          # ← 图捕获的入场券
def _(x, residual, weight, eps):
    return torch.empty_like(x), torch.empty_like(residual)

fused_add_rmsnorm.register_autograd(backward, kwargs={})   # 推理也必须注册
```

三个容易忽略的点：

1. **fake 实现的形状/dtype 必须与真实实现严格一致**。差一个维度，
   capture 阶段推导出的图就是错的，而错误会在 replay 时才暴露。
2. **autograd 必须显式注册**。推理不需要反向，但「不注册」会让 PyTorch
   在 `requires_grad` 场景下静默返回 None，埋下后续诡异的 NaN。
3. **多输出要用 Tuple 注解**。`fused_add_rmsnorm` 返回 `(y, new_residual)`，
   schema 会推导成 `-> (Tensor, Tensor)`；写成 list 会注册失败。

### 步骤 2：替换 forward（`monkey_patch.py`）

```python
orig = RMSNorm.forward
@functools.wraps(orig)
def forward(self, x, residual=None):
    if residual is None:            # ← 语义契约：必须保持上游的返回形态
        return orig(self, x)
    y, new_residual = op_add_rmsnorm(x, residual, self.weight,
                                     float(self.variance_epsilon))
    return y, new_residual
```

`residual is None` 这一行是整个 patch 最容易写错的地方：vLLM 在
`residual=None` 时返回单值，非 None 时返回二元组。搞错会在第 1 层就 shape mismatch，
而报错信息指向模型文件，很难定位到 patch。

### 步骤 3：启动前 import

```bash
python -c "from vllm_integration.monkey_patch import apply; apply()" && \
vllm serve $MODEL_PATH          # patch 必须发生在 LLM() 构造之前
```

推荐做成 `sitecustomize.py` 或 wrapper 脚本，但**不要**塞进 vLLM 源码目录。
A/B 对比时：同一个镜像，加/不加这一行即可。

## 3. 为什么不用「直接改模型文件」

| 维度 | custom op + patch | 直接改模型文件 |
|---|---|---|
| 侵入性 | 低，上游零改动 | 高，需要 fork 维护 |
| 升级成本 | 低，重跑一次验证 | 高，每次上游重构都要解冲突 |
| CUDA Graph | 需提供 fake/meta（学会了就是资产） | 天然在图内，但易踩 host 同步 |
| 调试 | 错误在 op 边界可见 | 错误混在模型前向里 |
| 面试说服力 | 强：能讲清 dispatch 与图捕获 | 中：易被认为是「改代码」而非「做系统」 |

代价也要写清：patch 依赖类名与方法签名，**vLLM 版本升级必须重新验证**。
所以 `requirements.txt` 里 vLLM 版本是硬锁定的，升级是一个独立任务，不是顺手做。

## 4. CUDA Graph 兼容性：五类失败模式

五类现象的速查表（现象 / 根因 / 对策 / 由哪个测试覆盖）放在
[`vllm_integration/README.md`](../vllm_integration/README.md)——那里离代码更近，
改测试时顺手就能改表，避免同一张表在三个地方各维护一份。

这里只记两条比表格更重要的判断：

- **排查顺序 1→5**：先排除高频项（首次编译、隐式主机同步），再怀疑指针固化与静态缓冲。
  顺序反了会在低频问题上耗掉一整天。
- **先 eager 跑通再开 graph**，并且用最小复现把问题从 vLLM 里隔离出来。
  `test_cuda_graph.py` 就是这个隔离脚本。注意它的坏写法跑在**子进程**里：
  capture 中途抛错会让分配器的 `captures_underway` 计数停在非零，同进程后续
  任何 capture 都会在 `empty_cache()` 处崩，而报错点会落在两个测试之后——
  实测踩到过一次，注释写在 `_expect_bad_fails` 上方。

## 5. 一致性验证（三层，缺一不可）

| 层 | 验证内容 | 判据 | 工具 |
|---|---|---|---|
| 1 | 单步 logits | max\|Δ\| < 1e-2，top-1 一致 | `test_logits.py`（logprobs=20） |
| 2 | 生成结果 | 贪心 128 token 逐 token 相同 | `test_logits.py` |
| 3 | 压测指标 | 同配置下吞吐/TPOT 差异只来自优化本身 | `serve_bench.py` + 配置落盘 |

第 3 层最容易被忽略：如果基线跑在 `enforce_eager=True`、优化后跑在 graph 模式，
那测出来的「收益」里混着 graph 本身的收益。**必须同状态对比**，
或者把两者分开报（graph 收益 / 算子收益）。

## 6. 回滚与升级

```bash
# 回滚（不重启进程）
from vllm_integration.monkey_patch import restore; restore()

# 完全回滚（重启时不再 import patch）
export DECODE_KERNELS_DISABLE=1

# 升级 vLLM 后的检查清单
1) python -m vllm_integration.monkey_patch --dry-run   # 类是否还能定位
2) pytest vllm_integration -q -m vllm                 # logits 是否仍对齐
3) python -m vllm_integration.test_cuda_graph         # 五类模式是否仍通过
4) 重跑 baseline_matrix，确认基线本身没变              # 否则收益不可比
```

第 4 条是很多人漏掉的：升级 vLLM 本身就会改变 TPOT，
不重跑基线就把新版本的提升算成自己的优化。

## 7. 已知边界

- **本目录的 patch 一次都没在 vLLM 进程里执行过**：实测服务端是 vLLM 0.34.0、跑在
  WSL 之外的独立环境（本机 `import vllm` 失败），monkey patch 注入不进去；本机另装
  0.34.0 又需要 torch ≥ 2.8，会毁掉 torch 2.4.1 + triton 3.0.0 的已实测环境。
  所以这里交付的是**接口写法和失败模式分析**，不是「已经上线跑通」。
- 面向 vLLM `0.6.3.post1` 的 `RMSNorm.forward` / `SiluAndMul.forward` 签名与 packed
  布局写的。换版本或换模型（MLA、滑动窗口、MoE 路由）必须重跑 logits 对齐。
- RoPE 未自动挂载，方案见 `monkey_patch.patch_rope_documented()`。
- 只支持推理，autograd 显式抛错。
