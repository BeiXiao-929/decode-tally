"""PagedAttention Split-K 延迟基准：Triton 算子 vs PyTorch 参考实现。

为什么不并进 benchmark.py：那个脚本按 (N, hidden) 生成稠密输入，测的是
单算子在不同 batch 下的表现；PagedAttention 的输入是分页 KV + block table，
形状维度对不上，硬塞进去只会让 case 生成器变拧巴，不如单独一个文件。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from triton_ops.paged_attention import (HAS_TRITON, paged_attention_decode,
                                        ref_paged_attention)

DTYPE = torch.float16


def make_inputs(bsz: int, num_heads: int, num_kv_heads: int, head_dim: int,
                block_size: int, ctx: int):
    max_blocks = (ctx + block_size - 1) // block_size
    total = bsz * max_blocks + 4
    k = torch.randn((total, block_size, num_kv_heads, head_dim), dtype=DTYPE, device="cuda")
    v = torch.randn_like(k)
    # 打乱物理块映射，确保走的是真分页查表而不是连续拼接
    perm = torch.randperm(total, device="cuda", dtype=torch.int32)
    bt = perm[: bsz * max_blocks].reshape(bsz, max_blocks)
    q = torch.randn((bsz, num_heads, head_dim), dtype=DTYPE, device="cuda")
    lens = torch.tensor([ctx] * bsz, dtype=torch.int32, device="cuda")
    return q, k, v, bt, lens


def timeit(fn, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="PagedAttention Split-K 延迟基准")
    ap.add_argument("--ctx-list", default="512,1024,2048")
    ap.add_argument("--bsz", type=int, default=8, help="decode 时的并发请求数")
    ap.add_argument("--num-heads", type=int, default=16)
    ap.add_argument("--num-kv-heads", type=int, default=4, help="GQA：KV 头数")
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--num-splits", type=int, default=8, help="Split-K 的 K 段数")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--out", default="results")
    args = ap.parse_args(argv)

    if not torch.cuda.is_available() or not HAS_TRITON:
        print("[SKIP] 需要 CUDA + Triton")
        return 0

    print(f"GPU={torch.cuda.get_device_name(0)} bsz={args.bsz} "
          f"heads={args.num_heads}/{args.num_kv_heads} splits={args.num_splits}")
    print(f"{'ctx':>6} {'triton_ms':>10} {'torch_ms':>10} {'speedup':>9} {'max_err':>10}")

    rows = []
    for ctx in (int(x) for x in args.ctx_list.split(",")):
        q, k, v, bt, lens = make_inputs(args.bsz, args.num_heads,
                                        args.num_kv_heads, args.head_dim,
                                        args.block_size, ctx)
        out = paged_attention_decode(q, k, v, bt, lens, num_splits=args.num_splits)
        ref = ref_paged_attention(q, k, v, bt, lens)
        err = (out.float() - ref.float()).abs().max().item()

        t_triton = timeit(
            lambda: paged_attention_decode(q, k, v, bt, lens, num_splits=args.num_splits),
            args.warmup, args.iters)
        # 参考实现是 gather + einsum，ctx 大时很慢，少跑几轮免得整体等太久
        t_torch = timeit(lambda: ref_paged_attention(q, k, v, bt, lens),
                         max(2, args.warmup // 3), max(10, args.iters // 3))
        sp = t_torch / t_triton
        print(f"{ctx:>6} {t_triton:>10.3f} {t_torch:>10.3f} {sp:>8.2f}x {err:>10.2e}")
        rows.append({"ctx": ctx, "triton_ms": round(t_triton, 4),
                     "torch_ms": round(t_torch, 4), "speedup": round(sp, 3),
                     "max_abs_err": err, "bsz": args.bsz,
                     "num_splits": args.num_splits})

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    p = outdir / f"paged_bench_{time.strftime('%Y%m%d_%H%M%S')}.json"
    p.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写出 {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
