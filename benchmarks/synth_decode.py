"""benchmarks/synth_decode.py —— 合成 decode 负载，测「换算子」对每 token 时间的端到端影响。

为什么需要它
------------
真模型的端到端 A/B 需要把 monkey patch 注入**加载模型的进程**。本机实测该服务是
vLLM 0.34.0、跑在 WSL 之外（本机 `import vllm` 失败），无法注入；而在本机另装
0.34.0 要 torch ≥ 2.8，会摧毁已实测的 torch 2.4.1 + triton 3.0.0 环境。

于是改用**合成负载**：结构真实（24 层 / GQA / pre-norm / SwiGLU / 512 token KV）、
尺寸缩小（1.08B，fp16 约 2.2 GB，8 GB 卡可跑）、权重随机。同一份 decode 逻辑跑两遍，
只有三个算子换成融合实现。得到的是「每 token 省多少毫秒」的换算关系。

边界（必须写在报告里，否则是造假）
----------------------------------
- **不是 Qwen3.5-4B 的端到端结果**：尺寸、权重、tokenizer 都不同，绝对值不可对标。
- 不含 lm_head（省掉 300M 参数的 GEMV），也不含采样与调度开销 → 实测 TPOT 会偏乐观。
- 单请求、无 continuous batching，KV 长度固定为 --kv-len。
- 有效带宽 = 每步字节 / 实测时间，用来和硬件峰值对照，这才是可迁移的部分。

用法
----
    python -m benchmarks.synth_decode --layers 24 --hidden 2048 --kv-len 512 --steps 64
    # 扫描 batch 观察 decode 从带宽受限向计算受限的迁移拐点：
    python -m benchmarks.synth_decode --batches 1,2,4,8,16,32 --kv-len 512 --steps 32
"""
from __future__ import annotations

import argparse
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

from common import io  # noqa: E402
from common.env import DEFAULT_SEED, collect, set_seed  # noqa: E402
from triton_ops import reference as R  # noqa: E402
from triton_ops.rmsnorm_residual import fused_add_rmsnorm  # noqa: E402
from triton_ops.rope import build_tables, fused_rope  # noqa: E402
from triton_ops.swiglu import fused_swiglu  # noqa: E402

DTYPE = torch.float16


class Weights:
    """一层 Transformer 的随机权重；两套实现共用同一批张量，保证只差算子。"""

    def __init__(self, hidden: int, n_heads: int, n_kv: int, head_dim: int,
                 ffn: int, device: str):
        q_dim = n_heads * head_dim
        kv_dim = n_kv * head_dim
        g = lambda *shape: torch.randn(*shape, device=device, dtype=DTYPE) * 0.02  # noqa: E731
        self.ln1 = torch.ones(hidden, device=device, dtype=DTYPE)
        self.ln2 = torch.ones(hidden, device=device, dtype=DTYPE)
        self.wqkv = g(hidden, q_dim + 2 * kv_dim)
        self.wo = g(q_dim, hidden)
        self.w_gate = g(hidden, ffn)
        self.w_up = g(hidden, ffn)
        self.w_down = g(ffn, hidden)

    def nbytes(self) -> int:
        tot = 0
        for v in self.__dict__.values():
            if isinstance(v, torch.Tensor):
                tot += v.numel() * v.element_size()
        return tot


def build(args, batch: int = 1) -> Dict[str, Any]:
    dev = "cuda"
    ws = [Weights(args.hidden, args.n_heads, args.n_kv, args.head_dim,
                  args.ffn, dev) for _ in range(args.layers)]
    cos, sin = build_tables(max_pos=args.kv_len + 8, head_dim=args.head_dim,
                            device=dev, dtype=DTYPE)
    kv_shape = (batch, args.kv_len, args.n_kv, args.head_dim)
    # KV cache 预填随机值：这样每个测速步面对的都是固定长度的上下文，
    # 避免「位置越靠后越慢」把方差带进来（真实 decode 里 TPOT 会随位置上升）。
    kc = [torch.randn(*kv_shape, device=dev, dtype=DTYPE) for _ in range(args.layers)]
    vc = [torch.randn(*kv_shape, device=dev, dtype=DTYPE) for _ in range(args.layers)]
    x0 = torch.randn(batch, args.hidden, device=dev, dtype=DTYPE) * 0.02
    rep_n = args.n_heads // args.n_kv
    kall = [k.repeat_interleave(rep_n, dim=2) for k in kc]
    vall = [v.repeat_interleave(rep_n, dim=2) for v in vc]
    return {"ws": ws, "cos": cos, "sin": sin, "kc": kc, "vc": vc,
            "kall": kall, "vall": vall, "x0": x0, "batch": batch}


def step(args, fused: bool, st: Dict[str, Any]) -> torch.Tensor:
    """跑一层完整的 decode；fused=True 时三个算子用融合实现。"""
    norm = fused_add_rmsnorm if fused else R.baseline_add_rmsnorm
    rope = fused_rope if fused else R.baseline_rope
    swiglu = fused_swiglu if fused else R.baseline_swiglu
    ws, kc, vc = st["ws"], st["kc"], st["vc"]
    kall, vall = st["kall"], st["vall"]
    batch = st["batch"]
    pos = args.kv_len - 1
    pos_ids = torch.full((batch,), pos, device="cuda", dtype=torch.int64)
    cos_full, sin_full = st["cos"], st["sin"]
    cos_t = cos_full.index_select(0, pos_ids)
    sin_t = sin_full.index_select(0, pos_ids)

    x = st["x0"]
    residual = torch.zeros_like(x)
    for li, w in enumerate(ws):
        h, residual = norm(x, residual, w.ln1)

        qkv = h @ w.wqkv
        q_dim, kv_dim = args.n_heads * args.head_dim, args.n_kv * args.head_dim
        q = qkv[:, :q_dim].view(batch, args.n_heads, args.head_dim)
        k = qkv[:, q_dim:q_dim + kv_dim].view(batch, args.n_kv, args.head_dim)
        v = qkv[:, q_dim + kv_dim:].view(batch, args.n_kv, args.head_dim)

        if fused:
            # fused_rope 期望完整 [max_pos, half] 表并在 kernel 内按 pos_ids 索引
            q = rope(q, cos_full, sin_full, pos_ids)
            k = rope(k, cos_full, sin_full, pos_ids)
        else:
            q = rope(q, cos_t, sin_t)
            k = rope(k, cos_t, sin_t)

        kc[li][:, pos] = k
        vc[li][:, pos] = v
        k_all, v_all = kall[li], vall[li]
        scores = torch.einsum("bhd,blhd->bhl", q, k_all) / math.sqrt(args.head_dim)
        probs = torch.softmax(scores.float(), dim=-1).to(DTYPE)
        attn = torch.einsum("bhl,blhd->bhd", probs, v_all)
        x = attn.reshape(batch, q_dim) @ w.wo

        h, residual = norm(x, residual, w.ln2)
        gate = h @ w.w_gate
        up = h @ w.w_up
        act = swiglu(gate, up)
        x = act @ w.w_down
    return x


def bench(args, fused: bool, st: Dict[str, Any]) -> Dict[str, Any]:
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
          for _ in range(args.steps)]
    for _ in range(args.warmup):  # 预热：同时把 Triton kernel 编译进缓存
        step(args, fused, st)
    torch.cuda.synchronize()

    for i in range(args.steps):
        ev[i][0].record()
        step(args, fused, st)
        ev[i][1].record()
    torch.cuda.synchronize()
    ms = [s.elapsed_time(e) for s, e in ev]
    return {"median_ms": statistics.median(ms),
            "p10_ms": sorted(ms)[int(0.1 * (len(ms) - 1))],
            "p90_ms": sorted(ms)[int(0.9 * (len(ms) - 1))]}


def bottleneck_regime(ai: float, ridge_ai: float) -> str:
    if ai < ridge_ai * 0.7:
        return "memory-bound"
    if ai <= ridge_ai * 1.3:
        return "transition"
    return "compute-bound"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=24)
    ap.add_argument("--hidden", type=int, default=2048)
    ap.add_argument("--n-heads", type=int, default=16)
    ap.add_argument("--n-kv", type=int, default=4)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--ffn", type=int, default=5632)
    ap.add_argument("--kv-len", type=int, default=512)
    ap.add_argument("--batches", default="1", help="逗号分隔 batch 列表，如 1,2,4,8,16")
    ap.add_argument("--ridge-ai", type=float, default=42.7,
                    help="硬件 Roofline 拐点 FLOP/Byte（RTX 4060 Laptop FP32=42.7）")
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--out", default="results/synth")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args(argv)

    set_seed(args.seed)
    if not torch.cuda.is_available():
        print("[SKIP] 无 CUDA", file=sys.stderr)
        return 0

    batches = [int(b) for b in args.batches.split(",") if b.strip()]
    rows: List[Dict[str, Any]] = []
    for batch in batches:
        st = build(args, batch=batch)
        ws = st["ws"]

        wbytes = sum(w.nbytes() for w in ws)
        kv_bytes = 2 * args.layers * args.n_kv * args.head_dim * args.kv_len * 2 * batch
        per_step = wbytes + kv_bytes + batch * args.hidden * 2 * 4
        params = sum(sum(v.numel() for v in w.__dict__.values()
                         if isinstance(v, torch.Tensor)) for w in ws)
        step_flops = (2.0 * params * batch
                      + 4.0 * args.layers * args.n_heads * args.head_dim * args.kv_len * batch)
        ai = step_flops / per_step
        regime = bottleneck_regime(ai, args.ridge_ai)

        print(f"合成模型：batch={batch} / {args.layers} 层 / hidden {args.hidden} / "
              f"kv_len {args.kv_len} / AI={ai:.2f} ({regime})")
        print(f"参数量 {params/1e9:.3f} B（fp16 ≈ {wbytes/1e9:.2f} GB），"
              f"每步字节 ≈ {per_step/1e9:.2f} GB")

        res: Dict[str, Dict[str, Any]] = {}
        for name, fused in (("baseline", False), ("fused", True)):
            print(f"  {name} 跑 {args.warmup}+{args.steps} 步 ...", end="", flush=True)
            res[name] = bench(args, fused, st)
            r = res[name]
            print(f" {r['median_ms']:.3f} ms/step "
                  f"({per_step / (r['median_ms'] * 1e-3) / 1e9:.0f} GB/s)")

        b, f = res["baseline"], res["fused"]
        speedup = b["median_ms"] / f["median_ms"]
        gbps_b = per_step / (b["median_ms"] * 1e-3) / 1e9
        gbps_f = per_step / (f["median_ms"] * 1e-3) / 1e9

        for name, r, gb in (("baseline", b, gbps_b), ("fused", f, gbps_f)):
            rows.append({
                "batch": batch,
                "impl": name,
                "median_ms": round(r["median_ms"], 4),
                "p10_ms": round(r["p10_ms"], 4),
                "p90_ms": round(r["p90_ms"], 4),
                "tok_s": round(1000 * batch / r["median_ms"], 2),
                "eff_gbps": round(gb, 1),
                "arith_intensity": round(ai, 2),
                "regime": regime,
                "speedup": round(speedup, 3) if name == "fused" else 1.0,
                "layers": args.layers,
                "hidden": args.hidden,
                "kv_len": args.kv_len,
                "params_b": round(params / 1e9, 3),
                "step_bytes_gb": round(per_step / 1e9, 3),
            })

    env = collect(seed=args.seed, extra={"module": "benchmarks.synth_decode",
                                         "note": "synthetic-1B-random-weights"})
    out = io.write_csv(io.result_path("synth", args.out), rows, env,
                       extra_meta={"steps": args.steps, "warmup": args.warmup,
                                   "batches": args.batches, "ridge_ai": args.ridge_ai})
    print(f"\n写出 {out}")
    print("\n| batch | impl | ms/step | tok/s | 有效带宽 GB/s | AI | 瓶颈区 | 加速比 |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['batch']} | {r['impl']} | {r['median_ms']} | {r['tok_s']} "
              f"| {r['eff_gbps']} | {r['arith_intensity']} | {r['regime']} | {r['speedup']} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
