"""triton_ops/rmsnorm_residual.py —— Fused Residual Add + RMSNorm。

文件职责
--------
一个 kernel 完成 `s = x + residual; y = s * rsqrt(mean(s^2)+eps) * w`，
并把 `s` 写回（下一层残差连接要用）。对应 vLLM 里
`RMSNorm.forward(x, residual)` 的融合路径。

接口契约（三个算子统一，见 docs/technical_report.md 4.4）
--------------------------------------------------------
    fused_add_rmsnorm(x, residual, weight, eps) -> (y, new_residual)
    x, residual: [N, H] 连续，同 dtype（fp16/bf16/fp32）
    weight:      [H]
    返回：y 与 new_residual 都是新张量（不原地改入参）

为什么归约要两级
----------------
直接 `tl.sum` 对整行归约，Triton 会在 block 内做 warp shuffle + SMEM 归约，
本质已是两级；不要自己写 atomic 到全局，那会把访存受限的 kernel 变成同步受限。

TODO
----
[ ] 向量化：以 float4 为单位载入（H 不被 4 整除时走尾部标量），降低 LSU 指令数
[ ] autotune：对 H=2048/3584/4096/5120 建立配置缓存，并在 capture 前预热所有分支
[ ] 支持 3D 输入 [B, S, H]（当前只接受 2D，调用方自行 view）
[ ] H > 65536 时改为多 program 协作归约（当前 BLOCK 上限受 SMEM 限制）
[ ] 统计 ncu 的 dram bytes，与 reference.bytes_add_rmsnorm 的理论值对账

验收标准
--------
- rtol 1e-2 / atol 1e-3 内与 reference.ref_add_rmsnorm 对齐（fp16）
- 相对 baseline_add_rmsnorm，kernel 数从 4–5 降到 1（nsys 可数）
- 访存字节数下降接近理论值 20%（严格口径）且不低于 15%，差额需在报告解释
"""
from __future__ import annotations

import torch

try:  # triton 缺失时模块仍需可导入（smoke 目标依赖这一点）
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
    """返回 (y, new_residual)。CUDA + triton 时走融合 kernel。"""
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
    BLOCK = triton.next_power_of_2(H)
    num_warps = 8 if BLOCK >= 4096 else (4 if BLOCK >= 1024 else 1)

    _fused_add_rmsnorm_kernel[(N,)](
        x, residual, weight, y, new_residual,
        x.stride(0), H, eps,
        BLOCK=BLOCK, num_warps=num_warps,
    )
    return y, new_residual


def implementation() -> str:
    """测试用：返回当前环境实际会走哪条路径。"""
    return "triton" if HAS_TRITON else "torch_fallback"


__all__ = ["fused_add_rmsnorm", "implementation", "HAS_TRITON"]
