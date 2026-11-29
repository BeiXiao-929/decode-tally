"""Fused SwiGLU。价值在 HBM 往返 5E→3E，不在那 3 次乘加。"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore
    tl = None  # type: ignore
    HAS_TRITON = False

_WARNED = False


if HAS_TRITON:

    @triton.jit
    def _swiglu_kernel(gate_ptr, up_ptr, out_ptr, n_elem, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elem
        g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        # 别用 tl.silu：各版本实现不一致，显式 1/(1+exp(-x)) 才跨版本可比
        y = (g / (1.0 + tl.exp(-g))) * u
        tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _swiglu_packed_kernel(p_ptr, out_ptr, H,
                              BLOCK: tl.constexpr):
        # packed 是 vLLM gate_up_proj 的原生布局，按 stride=2H 直读
        # 先 chunk 再 contiguous 会多一次整块拷贝，融合省的带宽全还回去
        row = tl.program_id(0)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = cols < H
        base = row * (2 * H)
        g = tl.load(p_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(p_ptr + base + H + cols, mask=mask, other=0.0).to(tl.float32)
        y = (g / (1.0 + tl.exp(-g))) * u
        tl.store(out_ptr + row * H + cols, y.to(out_ptr.dtype.element_ty), mask=mask)


def _torch_fallback(gate, up):
    global _WARNED
    if not _WARNED:
        print("[WARN] SwiGLU 走 PyTorch 路径（无 CUDA 或未安装 triton），性能数字无效。")
        _WARNED = True
    return torch.nn.functional.silu(gate) * up


def fused_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    if gate.shape != up.shape:
        raise ValueError(f"gate/up 形状不一致：{tuple(gate.shape)} vs {tuple(up.shape)}")
    if not (HAS_TRITON and gate.is_cuda):
        return _torch_fallback(gate, up)

    gate = gate.contiguous()
    up = up.contiguous()
    out = torch.empty_like(gate)
    n = gate.numel()
    BLOCK = 1024
    _swiglu_kernel[(triton.cdiv(n, BLOCK),)](
        gate, up, out, n, BLOCK=BLOCK, num_warps=4,
    )
    return out


def fused_swiglu_packed(packed: torch.Tensor) -> torch.Tensor:
    if packed.dim() != 2 or packed.shape[-1] % 2 != 0:
        raise ValueError(f"期望 [N, 2*ffn]，实际 {tuple(packed.shape)}")
    if not (HAS_TRITON and packed.is_cuda):
        gate, up = packed.chunk(2, dim=-1)
        return _torch_fallback(gate.contiguous(), up.contiguous())

    packed = packed.contiguous()
    n, two_h = packed.shape
    H = two_h // 2
    out = torch.empty((n, H), dtype=packed.dtype, device=packed.device)
    BLOCK = 1024
    _swiglu_packed_kernel[(n, triton.cdiv(H, BLOCK))](
        packed, out, H, BLOCK=BLOCK, num_warps=4,
    )
    return out


def implementation() -> str:
    return "triton" if HAS_TRITON else "torch_fallback"


__all__ = ["fused_swiglu", "fused_swiglu_packed", "implementation", "HAS_TRITON"]
