"""triton_ops/swiglu.py —— Fused SwiGLU。

文件职责
--------
一个 kernel 完成 `out = silu(gate) * up`，消掉中间激活张量（silu 的输出）
的写回与再读。理论访存 5E -> 3E，降幅 40%，这是三个算子里收益最大的一个，
也是「FFN 越大越值得融合」的物理解释。

接口契约
--------
    fused_swiglu(gate, up) -> out
    gate, up: [N, ffn] 连续，同 dtype
    out:      [N, ffn]

    可选 packed 形式：
    fused_swiglu_packed(packed) -> out     # packed: [N, 2*ffn]，前一半 gate 后一半 up

为什么不用 gate * sigmoid(gate) * up 一行写完
--------------------------------------------
一行 PyTorch 会 launch sigmoid、mul、mul 三个 elementwise kernel，
中间结果全部落 HBM。融合的价值不在 FLOPs（只有 3 次乘加），
而在把 5 次 HBM 往返压到 3 次。

TODO
----
[x] packed 形式用 stride 直读（已实现 `_swiglu_packed_kernel`，对应 vLLM 的 gate_up_proj 布局）
[ ] 按 BLOCK 做 autotune（ffn=18944 与 11008 的最优 BLOCK 不同）
[ ] 支持 fp8 输入（需要 dequant scale，属后续扩展，不在本期范围）
[ ] 与 down_proj 的 GEMM 融合（真正的上限，但需要改 GEMM，属超出范围，只在报告里讨论）

验收标准
--------
- rtol 1e-2 / atol 1e-3 内与 reference.ref_swiglu 对齐（fp16）
- kernel 数从 2–3 降到 1；访存下降 >= 35%（理论 40%，差额来自 launch 与尾块）
- ffn=18944 时收益应高于 ffn=11008（验证「FFN 越大越值」的结论）
"""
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
        # silu = x * sigmoid(x)；用 1/(1+exp(-x)) 显式写，避免依赖 tl.silu 的版本差异
        y = (g / (1.0 + tl.exp(-g))) * u
        tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _swiglu_packed_kernel(p_ptr, out_ptr, H,
                              BLOCK: tl.constexpr):
        """packed: [N, 2H]，前 H 是 gate、后 H 是 up。

        关键点：直接按行 stride=2H 寻址，**不做 chunk+contiguous**。
        vLLM 的 gate_up_proj 输出就是这个布局，一次多余拷贝就会把融合的收益吃掉。
        """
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
    """packed: [N, 2*ffn]，前半 gate 后半 up。返回 [N, ffn]。

    走 stride 直读的独立 kernel：`chunk` 得到的是 stride=2H 的 view，
    直接喂给标量 kernel 会触发 `.contiguous()` 拷贝，等于把融合省的带宽花回去。
    """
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
