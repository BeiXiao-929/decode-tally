"""Fused RoPE（rotate-half）。position_ids 进 kernel，省一次 index_select launch。"""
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
    def _rope_kernel(
        x_ptr, cos_ptr, sin_ptr, pos_ptr, out_ptr,
        n_heads, head_dim,
        HALF: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        # 按 (token, head) 起 program：每 program 128 元素贴 BLOCK
        # 按 token 起会变成单 program 3584 元素 + head 循环，num_warps 也压不住
        pid = tl.program_id(0)
        token = pid // n_heads
        head = pid % n_heads

        pos = tl.load(pos_ptr + token).to(tl.int64)
        offs = tl.arange(0, BLOCK)
        mask = offs < HALF

        base = (token * n_heads + head) * head_dim
        x1 = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(x_ptr + base + HALF + offs, mask=mask, other=0.0).to(tl.float32)

        cbase = pos * HALF
        c = tl.load(cos_ptr + cbase + offs, mask=mask, other=0.0).to(tl.float32)
        s = tl.load(sin_ptr + cbase + offs, mask=mask, other=0.0).to(tl.float32)

        o1 = x1 * c - x2 * s
        o2 = x1 * s + x2 * c
        tl.store(out_ptr + base + offs, o1.to(out_ptr.dtype.element_ty), mask=mask)
        tl.store(out_ptr + base + HALF + offs, o2.to(out_ptr.dtype.element_ty), mask=mask)


def _torch_fallback(x, cos, sin, position_ids):
    global _WARNED
    if not _WARNED:
        print("[WARN] RoPE 走 PyTorch 路径（无 CUDA 或未安装 triton），性能数字无效。")
        _WARNED = True
    c = cos.index_select(0, position_ids).unsqueeze(-2)
    s = sin.index_select(0, position_ids).unsqueeze(-2)
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


def fused_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
               position_ids: torch.Tensor) -> torch.Tensor:
    if x.dim() != 3:
        raise ValueError(f"期望 [N, n_heads, head_dim]，实际 {tuple(x.shape)}")
    head_dim = x.shape[-1]
    if head_dim % 2 != 0:
        raise ValueError("head_dim 必须为偶数（rotate-half 要求）")
    # 只吃半维表；传进 full-dim（重复拼接）会静默算错
    if cos.shape[-1] != head_dim // 2:
        raise ValueError(
            f"cos 最后一维应为 head_dim//2={head_dim // 2}，实际 {cos.shape[-1]}；"
            "若模型用 full-dim 表（重复拼接），请先取前一半")
    if not (HAS_TRITON and x.is_cuda):
        return _torch_fallback(x, cos, sin, position_ids)

    x = x.contiguous()
    out = torch.empty_like(x)
    N, n_heads = x.shape[0], x.shape[1]
    HALF = head_dim // 2
    BLOCK = triton.next_power_of_2(HALF)
    _rope_kernel[(N * n_heads,)](
        x, cos, sin, position_ids.to(torch.int64), out,
        n_heads, head_dim,
        HALF=HALF, BLOCK=BLOCK, num_warps=1,
    )
    return out


def build_tables(max_pos: int, head_dim: int, base: float = 10000.0,
                 device: str = "cpu", dtype: torch.dtype = torch.float32):
    # 表用 fp32 建；跟输入走 fp16 会在长 position 上掉精度
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    t = torch.arange(max_pos, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return freqs.cos().to(dtype), freqs.sin().to(dtype)


def implementation() -> str:
    return "triton" if HAS_TRITON else "torch_fallback"


__all__ = ["fused_rope", "build_tables", "implementation", "HAS_TRITON"]
