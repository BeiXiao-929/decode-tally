"""triton_ops/reference.py —— PyTorch 参考实现与访存账本。

文件职责
--------
1. 提供三个算子的**正确性参考**（fp32 内部累加，输出转回原 dtype）
2. 提供**性能基线**：刻意用「串联的多个 PyTorch op」模拟未融合实现，
   这样融合收益的分母是真实存在的 kernel 序列，而不是我手写的慢实现
3. 提供**访存账本**：把每个实现的 HBM 读写字节数显式列出来，
   benchmark 的「访存下降 XX%」必须由这里的公式算出，不能凭感觉写

为什么基线必须写成多个 op 串联
-----------------------------
如果基线写成 `y = (x + r) * torch.rsqrt((x + r).pow(2).mean(-1)) * w` 一行，
PyTorch 只会 launch 同样多个 kernel，但中间张量的 dtype 提升（fp16 -> fp32）
会让访存量翻倍，收益虚高。所以要显式控制 dtype，让基线与真实框架
（vLLM 的 RMSNorm.forward + residual add）的 kernel 序列一一对应。

TODO
----
[ ] 增加「对齐真实 vLLM 实现」的基线版本（直接 import vllm.model_executor.layers.layernorm）
[ ] 把账本抽成 dataclass，便于 benchmark 直接序列化到 CSV
[ ] 增加 bf16 路径（当前只覆盖 fp16/fp32；bf16 的 rsqrt 精度不同，需单独设容差）

验收标准
--------
- 参考实现在 CPU 与 CUDA 上结果一致（同 dtype，allclose 1e-5）
- bytes_* 函数的返回值满足 sum(read)+sum(write) == total，且 total 与手算一致
- 三个参考实现都不含 in-place 修改入参（测试会用 clone 检查）
"""
from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn.functional as F

# --------------------------------------------------------------------------- #
# 正确性参考：fp32 累加，输出回原 dtype
# --------------------------------------------------------------------------- #
def ref_add_rmsnorm(x: torch.Tensor, residual: torch.Tensor,
                    weight: torch.Tensor, eps: float = 1e-6):
    """数学定义版：s = x + r; y = s / rms(s) * w。返回 (y, s)。"""
    s = (x.float() + residual.float())
    var = s.pow(2).mean(dim=-1, keepdim=True)
    y = s * torch.rsqrt(var + eps) * weight.float()
    return y.to(x.dtype), s.to(residual.dtype)


def ref_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """rotate-half 版 RoPE（与 HF Llama/Qwen 一致）。

    x: [N, H, D]（N = token 数，H = head 数，D = head_dim）
    cos/sin: [max_pos, D/2]，调用方已按 position_ids gather 成 [N, D/2]
    """
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2].float(), x[..., d2:].float()
    c = cos.float().unsqueeze(-2)
    s = sin.float().unsqueeze(-2)
    o1 = x1 * c - x2 * s
    o2 = x1 * s + x2 * c
    return torch.cat([o1, o2], dim=-1).to(x.dtype)


def ref_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """out = silu(gate) * up，silu(x) = x * sigmoid(x)。"""
    g = gate.float()
    return (g * torch.sigmoid(g) * up.float()).to(gate.dtype)


# --------------------------------------------------------------------------- #
# 性能基线：串联 op，模拟未融合实现（kernel 序列与真实框架一一对应）
# --------------------------------------------------------------------------- #
def baseline_add_rmsnorm(x: torch.Tensor, residual: torch.Tensor,
                         weight: torch.Tensor, eps: float = 1e-6):
    """未融合基线：add 写回 residual -> 单独 kernel 做平方/均值 -> 单独 kernel 归一化。

    与 ref_add_rmsnorm 数值一致，但走 3–4 个 kernel，中间结果落 HBM。
    """
    s = torch.add(x, residual)                     # kernel 1: 读 x, r；写 s
    var = s.pow(2).mean(dim=-1, keepdim=True)      # kernel 2: 读 s；写 var（极小）
    rrms = torch.rsqrt(var + eps)                  # kernel 3: 读 var；写 rrms（极小）
    y = torch.mul(torch.mul(s, rrms), weight)      # kernel 4–5: 读 s, rrms, w；写 y
    return y, s


def baseline_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """未融合基线：先 rotate_half（切片 + 取负 + cat），再做两次乘加。

    与 HF 的 `apply_rotary_pos_emb` 一一对应。注意 HF 的 cos/sin 缓存是**全维**的
    （`torch.cat((freqs, freqs), dim=-1)` 拼成 head_dim），而本项目 kernel 用的是
    半维表，所以这里先把表拼成全维再相乘——少这一步就会报
    "size of tensor a (64) must match tensor b (32)"。

    kernel 序列：cat(rot) -> cat(表) -> mul -> mul -> add，共 4–5 次 HBM 往返，
    正是融合实现要压掉的部分。
    """
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    rot = torch.cat([-x2, x1], dim=-1)                  # rotate_half
    c = torch.cat([cos, cos], dim=-1).unsqueeze(-2)     # 半维表 -> 全维，与 HF 一致
    s = torch.cat([sin, sin], dim=-1).unsqueeze(-2)
    return torch.add(torch.mul(x, c), torch.mul(rot, s))


def baseline_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """未融合基线：silu 单独一个 kernel，乘法再一个 kernel。"""
    return torch.mul(F.silu(gate), up)


# --------------------------------------------------------------------------- #
# 访存账本（单位：元素个数 E = N*H；weight 单独按 H 计，见 note）
# --------------------------------------------------------------------------- #
def bytes_add_rmsnorm(n_tokens: int, hidden: int, dtype_bytes: int = 2) -> Dict[str, Dict[str, int]]:
    """fused_add_rmsnorm 的 HBM 账本。

    元素数 E = n_tokens * hidden。weight 只有 hidden 个元素，且常驻 L2，
    因此不计入主账（在 note 中说明，避免与设计文档的 6N->4N 口径对不上时误判）。

    返回 {"fused": {...}, "baseline": {...}, "theoretical_reduction": float}
    """
    E = n_tokens * hidden
    fused = {
        "read_x": E,
        "read_residual": E,
        "write_residual": E,   # 残差必须写回（下一层要用），这是 vLLM 的契约
        "write_y": E,
    }
    baseline = {
        "read_x": E,
        "read_residual": E,
        "write_residual": E,   # torch.add(x, r) 的结果要落盘
        "read_residual_again": E,
        "write_y": E,
    }
    # 设计文档口径：读写各计一次 weight 广播（6N->4N = 33%）
    # 严格 HBM 口径：weight 命中 L2，不计（5E->4E = 20%）
    doc_baseline_total = 6 * E
    tight_baseline_total = sum(baseline.values())
    fused_total = sum(fused.values())
    return {
        "fused": fused,
        "baseline": baseline,
        "fused_total_bytes": fused_total * dtype_bytes,
        "baseline_total_bytes": tight_baseline_total * dtype_bytes,
        "theoretical_reduction": 1.0 - fused_total / tight_baseline_total,
        "theoretical_reduction_doc_convention": 1.0 - fused_total / doc_baseline_total,
    }


def bytes_rope(n_tokens: int, n_heads: int, head_dim: int,
               dtype_bytes: int = 2) -> Dict[str, object]:
    """fused_rmsnorm_rope / rope 的账本。

    融合版：读 x 一次，写 out 一次；cos/sin 按 [n_tokens, head_dim/2] 计。
    基线：切片 + cat 会产生一次额外写读（rot 张量），再加两次乘法的读写。
    """
    E = n_tokens * n_heads * head_dim
    table = n_tokens * (head_dim // 2)
    fused = {"read_x": E, "read_table": 2 * table, "write_out": E}
    baseline = {
        "read_x": E,
        "write_rot": E,
        "read_x_again": E,
        "read_rot": E,
        "read_table": 2 * table,
        "write_out": E,
    }
    ft = sum(fused.values())
    bt = sum(baseline.values())
    return {
        "fused": fused,
        "baseline": baseline,
        "fused_total_bytes": ft * dtype_bytes,
        "baseline_total_bytes": bt * dtype_bytes,
        "theoretical_reduction": 1.0 - ft / bt,
    }


def bytes_swiglu(n_tokens: int, ffn: int, dtype_bytes: int = 2) -> Dict[str, object]:
    """fused_swiglu 的账本：E = n_tokens * ffn。

    基线 5E（读 gate、读 up、写 silu、读 silu、写 out），融合 3E（读 gate、读 up、写 out），
    理论降幅 40% —— 与设计文档一致，这也解释了为什么 FFN 越大 SwiGLU 融合越值。
    """
    E = n_tokens * ffn
    fused = {"read_gate": E, "read_up": E, "write_out": E}
    baseline = {"read_gate": E, "write_silu": E, "read_silu": E, "read_up": E, "write_out": E}
    ft, bt = sum(fused.values()), sum(baseline.values())
    return {
        "fused": fused,
        "baseline": baseline,
        "fused_total_bytes": ft * dtype_bytes,
        "baseline_total_bytes": bt * dtype_bytes,
        "theoretical_reduction": 1.0 - ft / bt,
    }


def describe(ledger: Dict[str, object], name: str) -> str:
    """一行摘要，用于 benchmark 日志。"""
    ft = ledger["fused_total_bytes"] / 1e6
    bt = ledger["baseline_total_bytes"] / 1e6
    return (f"{name}: 理论访存 {bt:.2f} MB -> {ft:.2f} MB "
            f"(-{ledger['theoretical_reduction'] * 100:.1f}%)")


__all__: List[str] = [
    "ref_add_rmsnorm", "ref_rope", "ref_swiglu",
    "baseline_add_rmsnorm", "baseline_rope", "baseline_swiglu",
    "bytes_add_rmsnorm", "bytes_rope", "bytes_swiglu", "describe",
]
