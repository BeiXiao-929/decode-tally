"""triton_ops/rope.py —— Fused RoPE（rotate-half 版）。

文件职责
--------
一个 kernel 完成「按 position_ids 取 cos/sin + 旋转 + 写回」，
消掉 HF 实现里的 cat/切片拷贝与两次独立乘加。

接口契约
--------
    fused_rope(x, cos, sin, position_ids) -> out
    x:            [N, n_heads, head_dim] 连续
    cos/sin:      [max_pos, head_dim//2]（不是 gather 后的 [N, ...]）
    position_ids: [N] int64
    out:          [N, n_heads, head_dim]

把 position_ids 传进 kernel 而不是在外面 gather，是为了避免多一个
`index_select` kernel——Decode 阶段 N 很小，任何额外 launch 都会摊薄收益。

为什么按 (token, head) 起 program 而不是按 token
-----------------------------------------------
一个 token 有 n_heads*head_dim 个元素（7B 模型是 28*128=3584），
按 token 起 program 时单 program 处理 3584 个元素且要做 head 循环；
按 (token, head) 起 program 每个处理 head_dim=128，粒度更贴 BLOCK，
也更容易让 num_warps=1 保持高占用。grid 大小 = N*n_heads，Decode 时很小。

TODO
----
[ ] 支持 rotary_dim < head_dim（部分旋转模型，如 GPT-J 的 25%）：尾部需原样拷贝
[ ] 支持 Neox 风格「前后半交错」布局（当前只支持 rotate-half）
[ ] 支持非连续输入（当前 contiguous() 会隐式拷贝，需在文档里标注这个成本）
[ ] cos/sin 用 fp32 预计算后以 fp32 传入（当前跟随输入 dtype，fp16 表会掉精度）
[ ] 融合进 add_rmsnorm：第二优先插入点，融合后每层再省一次读写

验收标准
--------
- rtol 1e-2 / atol 1e-3 内与 reference.ref_rope 对齐（fp16）
- 覆盖变长 position（如 position_ids = [0, 5, 5, 1023]）时结果仍正确
- kernel 数相对 baseline_rope 从 4 降到 1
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
    def _rope_kernel(
        x_ptr, cos_ptr, sin_ptr, pos_ptr, out_ptr,
        n_heads, head_dim,
        HALF: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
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
    """构造 cos/sin 表（[max_pos, head_dim//2]），供参考实现与 kernel 共用。"""
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    t = torch.arange(max_pos, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return freqs.cos().to(dtype), freqs.sin().to(dtype)


def implementation() -> str:
    return "triton" if HAS_TRITON else "torch_fallback"


__all__ = ["fused_rope", "build_tables", "implementation", "HAS_TRITON"]
