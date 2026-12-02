"""Triton Split-K PagedAttention（Decode 阶段单 token 查询，支持 GQA 与分页 block_tables）。"""
from __future__ import annotations

import math
from typing import Optional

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
    def _paged_attn_stage1_kernel(
        q_ptr, k_cache_ptr, v_cache_ptr, block_tables_ptr, ctx_lens_ptr,
        mid_max_ptr, mid_sum_ptr, mid_acc_ptr,
        stride_qb, stride_qh,
        stride_kb, stride_kt, stride_kh,
        stride_vb, stride_vt, stride_vh,
        stride_btb,
        stride_mb, stride_mh, stride_ms,
        stride_ab, stride_ah, stride_as,
        gqa_group_size, scale,
        NUM_SPLITS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        b = tl.program_id(0)
        h = tl.program_id(1)
        s = tl.program_id(2)
        kv_h = h // gqa_group_size

        ctx_len = tl.load(ctx_lens_ptr + b)
        total_blocks = tl.cdiv(ctx_len, BLOCK_SIZE)
        blocks_per_split = tl.cdiv(total_blocks, NUM_SPLITS)
        start_blk = s * blocks_per_split
        end_blk = tl.minimum(total_blocks, start_blk + blocks_per_split)

        offs_d = tl.arange(0, HEAD_DIM)
        q = tl.load(q_ptr + b * stride_qb + h * stride_qh + offs_d).to(tl.float32)

        m_i = -1e30
        l_i = 0.0
        acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

        if start_blk < end_blk:
            offs_t = tl.arange(0, BLOCK_SIZE)
            for blk_idx in range(start_blk, end_blk):
                phys_blk = tl.load(block_tables_ptr + b * stride_btb + blk_idx)
                tok_idx = blk_idx * BLOCK_SIZE + offs_t
                mask_t = tok_idx < ctx_len

                k_ptrs = (k_cache_ptr + phys_blk * stride_kb + offs_t[:, None] * stride_kt
                          + kv_h * stride_kh + offs_d[None, :])
                k = tl.load(k_ptrs, mask=mask_t[:, None], other=0.0).to(tl.float32)

                qk = tl.sum(q[None, :] * k, axis=1) * scale
                qk = tl.where(mask_t, qk, -1e30)

                blk_max = tl.max(qk, axis=0)
                new_max = tl.maximum(m_i, blk_max)
                alpha = tl.exp(m_i - new_max)
                p = tl.exp(qk - new_max)
                p = tl.where(mask_t, p, 0.0)

                l_i = l_i * alpha + tl.sum(p, axis=0)
                v_ptrs = (v_cache_ptr + phys_blk * stride_vb + offs_t[:, None] * stride_vt
                          + kv_h * stride_vh + offs_d[None, :])
                v = tl.load(v_ptrs, mask=mask_t[:, None], other=0.0).to(tl.float32)
                acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
                m_i = new_max

        tl.store(mid_max_ptr + b * stride_mb + h * stride_mh + s * stride_ms, m_i)
        tl.store(mid_sum_ptr + b * stride_mb + h * stride_mh + s * stride_ms, l_i)
        tl.store(mid_acc_ptr + b * stride_ab + h * stride_ah + s * stride_as + offs_d, acc)

    @triton.jit
    def _paged_attn_stage2_kernel(
        mid_max_ptr, mid_sum_ptr, mid_acc_ptr, out_ptr,
        stride_mb, stride_mh, stride_ms,
        stride_ab, stride_ah, stride_as,
        stride_ob, stride_oh,
        NUM_SPLITS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        b = tl.program_id(0)
        h = tl.program_id(1)
        offs_d = tl.arange(0, HEAD_DIM)

        m_tot = -1e30
        l_tot = 0.0
        acc_tot = tl.zeros([HEAD_DIM], dtype=tl.float32)

        for s in range(0, NUM_SPLITS):
            l_s = tl.load(mid_sum_ptr + b * stride_mb + h * stride_mh + s * stride_ms)
            if l_s > 0.0:
                m_s = tl.load(mid_max_ptr + b * stride_mb + h * stride_mh + s * stride_ms)
                acc_s = tl.load(mid_acc_ptr + b * stride_ab + h * stride_ah
                                + s * stride_as + offs_d)
                new_m = tl.maximum(m_tot, m_s)
                w_tot = tl.exp(m_tot - new_m) if l_tot > 0.0 else 0.0
                w_s = tl.exp(m_s - new_m)
                acc_tot = acc_tot * w_tot + acc_s * w_s
                l_tot = l_tot * w_tot + l_s * w_s
                m_tot = new_m

        out = acc_tot / tl.maximum(l_tot, 1e-12)
        tl.store(out_ptr + b * stride_ob + h * stride_oh + offs_d,
                 out.to(out_ptr.dtype.element_ty))


def ref_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    scale: Optional[float] = None,
) -> torch.Tensor:
    """PyTorch 参考实现：逐序列收集物理块后做标准 GQA scaled dot-product attention。"""
    bsz, num_heads, head_dim = q.shape
    _, block_size, num_kv_heads, _ = k_cache.shape
    group_size = num_heads // num_kv_heads
    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)

    out = torch.empty_like(q)
    for b in range(bsz):
        ctx = int(context_lens[b].item())
        if ctx <= 0:
            out[b].zero_()
            continue
        n_blk = (ctx + block_size - 1) // block_size
        phys = block_tables[b, :n_blk].long()
        k_seq = k_cache[phys].reshape(n_blk * block_size, num_kv_heads, head_dim)[:ctx]
        v_seq = v_cache[phys].reshape(n_blk * block_size, num_kv_heads, head_dim)[:ctx]
        if group_size > 1:
            k_seq = k_seq.repeat_interleave(group_size, dim=1)
            v_seq = v_seq.repeat_interleave(group_size, dim=1)
        # [H, 1, D] @ [H, D, ctx] -> [H, 1, ctx]
        scores = torch.matmul(
            q[b].float().unsqueeze(1),
            k_seq.float().permute(1, 2, 0),
        ) * scale
        probs = torch.softmax(scores, dim=-1)
        attn = torch.matmul(probs, v_seq.float().permute(1, 0, 2)).squeeze(1)
        out[b] = attn.to(q.dtype)
    return out


def paged_attention_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    scale: Optional[float] = None,
    num_splits: int = 4,
) -> torch.Tensor:
    """Split-K PagedAttention Decode 入口；无 Triton/CUDA 时自动回退到参考实现。"""
    if q.dim() != 3:
        raise ValueError(f"期望 q 为 [B, num_heads, head_dim]，实际 {tuple(q.shape)}")
    bsz, num_heads, head_dim = q.shape
    _, block_size, num_kv_heads, k_dim = k_cache.shape
    if k_dim != head_dim or v_cache.shape != k_cache.shape:
        raise ValueError("k_cache / v_cache 形状与 head_dim 不一致")
    if num_heads % num_kv_heads != 0:
        raise ValueError(f"num_heads ({num_heads}) 必须能整除 num_kv_heads ({num_kv_heads})")
    if head_dim & (head_dim - 1) != 0 or block_size & (block_size - 1) != 0:
        raise ValueError("head_dim 与 block_size 须为 2 的幂")

    if not (HAS_TRITON and q.is_cuda):
        global _WARNED
        if not _WARNED:
            print("[WARN] paged_attention_decode 走 PyTorch 参考路径（无 CUDA 或未安装 triton）。")
            _WARNED = True
        return ref_paged_attention(q, k_cache, v_cache, block_tables, context_lens, scale)

    q = q.contiguous()
    k_cache = k_cache.contiguous()
    v_cache = v_cache.contiguous()
    block_tables = block_tables.contiguous()
    context_lens = context_lens.contiguous()

    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)
    gqa_group_size = num_heads // num_kv_heads

    mid_max = torch.empty((bsz, num_heads, num_splits), dtype=torch.float32, device=q.device)
    mid_sum = torch.empty((bsz, num_heads, num_splits), dtype=torch.float32, device=q.device)
    mid_acc = torch.empty((bsz, num_heads, num_splits, head_dim), dtype=torch.float32, device=q.device)
    out = torch.empty_like(q)

    _paged_attn_stage1_kernel[(bsz, num_heads, num_splits)](
        q, k_cache, v_cache, block_tables, context_lens,
        mid_max, mid_sum, mid_acc,
        q.stride(0), q.stride(1),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
        block_tables.stride(0),
        mid_max.stride(0), mid_max.stride(1), mid_max.stride(2),
        mid_acc.stride(0), mid_acc.stride(1), mid_acc.stride(2),
        gqa_group_size, scale,
        NUM_SPLITS=num_splits,
        BLOCK_SIZE=block_size,
        HEAD_DIM=head_dim,
        num_warps=4,
    )
    _paged_attn_stage2_kernel[(bsz, num_heads)](
        mid_max, mid_sum, mid_acc, out,
        mid_max.stride(0), mid_max.stride(1), mid_max.stride(2),
        mid_acc.stride(0), mid_acc.stride(1), mid_acc.stride(2),
        out.stride(0), out.stride(1),
        NUM_SPLITS=num_splits,
        HEAD_DIM=head_dim,
        num_warps=2,
    )
    return out


__all__ = ["paged_attention_decode", "ref_paged_attention", "HAS_TRITON"]
