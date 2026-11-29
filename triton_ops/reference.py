"""参考实现 + 访存账本。基线必须是串联 op，不能写成一行。"""
from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn.functional as F


def ref_add_rmsnorm(x: torch.Tensor, residual: torch.Tensor,
                    weight: torch.Tensor, eps: float = 1e-6):
    s = (x.float() + residual.float())
    var = s.pow(2).mean(dim=-1, keepdim=True)
    y = s * torch.rsqrt(var + eps) * weight.float()
    return y.to(x.dtype), s.to(residual.dtype)


def ref_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2].float(), x[..., d2:].float()
    c = cos.float().unsqueeze(-2)
    s = sin.float().unsqueeze(-2)
    o1 = x1 * c - x2 * s
    o2 = x1 * s + x2 * c
    return torch.cat([o1, o2], dim=-1).to(x.dtype)


def ref_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    g = gate.float()
    return (g * torch.sigmoid(g) * up.float()).to(gate.dtype)


def baseline_add_rmsnorm(x: torch.Tensor, residual: torch.Tensor,
                         weight: torch.Tensor, eps: float = 1e-6):
    # 别合成一行：token 自动提 dtype 到 fp32，访存翻倍，收益虚高
    s = torch.add(x, residual)                     # 读 x, r；写 s
    var = s.pow(2).mean(dim=-1, keepdim=True)      # 读 s；写 var（极小）
    rrms = torch.rsqrt(var + eps)                  # 读 var；写 rrms（极小）
    y = torch.mul(torch.mul(s, rrms), weight)      # 读 s, rrms, w；写 y
    return y, s


def baseline_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    rot = torch.cat([-x2, x1], dim=-1)                  # rotate_half
    # HF 的 cos/sin 是全维表，这里必须拼两次
    # 少这步直接报 64 vs 32 的 size mismatch
    c = torch.cat([cos, cos], dim=-1).unsqueeze(-2)
    s = torch.cat([sin, sin], dim=-1).unsqueeze(-2)
    return torch.add(torch.mul(x, c), torch.mul(rot, s))


def baseline_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return torch.mul(F.silu(gate), up)


# 账本单位：元素个数 E；weight 按 H 计，常驻 L2 不进主账
def bytes_add_rmsnorm(n_tokens: int, hidden: int, dtype_bytes: int = 2) -> Dict[str, Dict[str, int]]:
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
    # 两套口径，跨文档对账时必须说清用哪套：
    # 设计文档 6N→4N = 33%（weight 广播各计一次）；严格 HBM 5E→4E = 20%（weight 命中 L2）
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
    # 基线 5E → 融合 3E，降 40%；FFN 越大越值就是这个 40% 乘以 ffn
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
    ft = ledger["fused_total_bytes"] / 1e6
    bt = ledger["baseline_total_bytes"] / 1e6
    return (f"{name}: 理论访存 {bt:.2f} MB -> {ft:.2f} MB "
            f"(-{ledger['theoretical_reduction'] * 100:.1f}%)")


__all__: List[str] = [
    "ref_add_rmsnorm", "ref_rope", "ref_swiglu",
    "baseline_add_rmsnorm", "baseline_rope", "baseline_swiglu",
    "bytes_add_rmsnorm", "bytes_rope", "bytes_swiglu", "describe",
]
