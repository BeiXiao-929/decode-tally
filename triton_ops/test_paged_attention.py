"""PagedAttention Split-K 单测与长上下文延迟基准（CPU 测参考等价，GPU 测 Triton 算子）。"""
from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from triton_ops.paged_attention import HAS_TRITON, paged_attention_decode, ref_paged_attention


def _make_paged_inputs(bsz: int, num_heads: int, num_kv_heads: int,
                       head_dim: int, block_size: int, ctx_lens: list[int],
                       dtype: torch.dtype, device: str):
    max_ctx = max(ctx_lens)
    max_blocks_per_seq = (max_ctx + block_size - 1) // block_size
    total_blocks = bsz * max_blocks_per_seq + 4

    k_cache = torch.randn((total_blocks, block_size, num_kv_heads, head_dim),
                          dtype=dtype, device=device)
    v_cache = torch.randn((total_blocks, block_size, num_kv_heads, head_dim),
                          dtype=dtype, device=device)
    # 故意打乱物理块映射，验证非连续分页查表
    perm = torch.randperm(total_blocks, device=device, dtype=torch.int32)
    block_tables = perm[: bsz * max_blocks_per_seq].reshape(bsz, max_blocks_per_seq)
    q = torch.randn((bsz, num_heads, head_dim), dtype=dtype, device=device)
    lens_t = torch.tensor(ctx_lens, dtype=torch.int32, device=device)
    return q, k_cache, v_cache, block_tables, lens_t


def test_ref_paged_attention_matches_dense_cpu():
    torch.manual_seed(42)
    q, kc, vc, bt, lens = _make_paged_inputs(
        bsz=2, num_heads=8, num_kv_heads=2, head_dim=64,
        block_size=16, ctx_lens=[19, 35], dtype=torch.float32, device="cpu",
    )
    out = ref_paged_attention(q, kc, vc, bt, lens)
    assert out.shape == q.shape

    # 用序列 0 的稠密拼接独立核对
    phys0 = bt[0, :2].long()
    k0 = kc[phys0].reshape(32, 2, 64)[:19].repeat_interleave(4, dim=1)
    v0 = vc[phys0].reshape(32, 2, 64)[:19].repeat_interleave(4, dim=1)
    scores = torch.einsum("hd,thd->ht", q[0], k0) / math.sqrt(64)
    expected0 = torch.einsum("ht,thd->hd", torch.softmax(scores, dim=-1), v0)
    torch.testing.assert_close(out[0], expected0, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON),
                    reason="Triton PagedAttention 需要 CUDA + triton")
@pytest.mark.parametrize("num_heads,num_kv_heads,block_size,ctx_lens", [
    (16, 4, 16, [17, 64, 129, 513]),
    (32, 8, 32, [33, 256, 1025]),
])
def test_triton_paged_attention_matches_ref(num_heads, num_kv_heads, block_size, ctx_lens):
    torch.manual_seed(0)
    q, kc, vc, bt, lens = _make_paged_inputs(
        bsz=len(ctx_lens), num_heads=num_heads, num_kv_heads=num_kv_heads,
        head_dim=128, block_size=block_size, ctx_lens=ctx_lens,
        dtype=torch.float16, device="cuda",
    )
    out = paged_attention_decode(q, kc, vc, bt, lens, num_splits=4)
    ref = ref_paged_attention(q, kc, vc, bt, lens)
    torch.testing.assert_close(out.float(), ref.float(), rtol=1e-2, atol=1e-3)
