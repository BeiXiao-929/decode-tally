"""Fused residual add + RMSNorm，一个 kernel 替掉 4–5 个 launch。"""
from __future__ import annotations

import torch

try:  # triton 缺失也要能 import，smoke 依赖这条
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover - 环境相关
    triton = None  # type: ignore
    tl = None  # type: ignore
    HAS_TRITON = False

_WARNED = False


if HAS_TRITON:

    @triton.jit
    def _fused_add_rmsnorm_kernel(
        x_ptr, r_ptr, w_ptr, y_ptr, ro_ptr,
        stride, H, eps,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < H
        base = row * stride

        x = tl.load(x_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(r_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        s = x + r

        # 残差必须写回：这是 vLLM 的语义契约，漏写会让下一层读到旧值
        tl.store(ro_ptr + base + cols,
                 s.to(ro_ptr.dtype.element_ty), mask=mask)

        var = tl.sum(s * s, axis=0) / H
        rrms = tl.rsqrt(var + eps)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(y_ptr + base + cols,
                 (s * rrms * w).to(y_ptr.dtype.element_ty), mask=mask)


def _torch_fallback(x, residual, weight, eps):
    global _WARNED
    if not _WARNED:
        print("[WARN] 未使用 Triton 融合实现（无 CUDA 或未安装 triton），"
              "已退回 PyTorch 串联：结果正确，但性能数字无效。")
        _WARNED = True
    s = x + residual
    var = s.float().pow(2).mean(dim=-1, keepdim=True)
    y = (s.float() * torch.rsqrt(var + eps) * weight.float()).to(x.dtype)
    return y, s


def fused_add_rmsnorm(x: torch.Tensor, residual: torch.Tensor,
                      weight: torch.Tensor, eps: float = 1e-6):
    if x.dim() != 2:
        raise ValueError(f"期望 [N, H] 二维输入，实际 {tuple(x.shape)}")
    if x.shape != residual.shape:
        raise ValueError(f"x 与 residual 形状不一致：{tuple(x.shape)} vs {tuple(residual.shape)}")
    if weight.numel() != x.shape[1]:
        raise ValueError(f"weight 长度 {weight.numel()} 与 hidden {x.shape[1]} 不一致")
    if not (HAS_TRITON and x.is_cuda):
        return _torch_fallback(x, residual, weight, eps)

    x = x.contiguous()
    residual = residual.contiguous()
    weight = weight.contiguous()
    N, H = x.shape

    y = torch.empty_like(x)
    new_residual = torch.empty_like(residual)
    # BLOCK 受 SMEM 限制，H > 64K 得改多 program 协作归约
    BLOCK = triton.next_power_of_2(H)
    num_warps = 8 if BLOCK >= 4096 else (4 if BLOCK >= 1024 else 1)

    _fused_add_rmsnorm_kernel[(N,)](
        x, residual, weight, y, new_residual,
        x.stride(0), H, eps,
        BLOCK=BLOCK, num_warps=num_warps,
    )
    return y, new_residual


def implementation() -> str:
    return "triton" if HAS_TRITON else "torch_fallback"


__all__ = ["fused_add_rmsnorm", "implementation", "HAS_TRITON"]
