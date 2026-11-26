"""triton_ops/benchmark.py —— 三个融合算子 vs PyTorch 串联的性能对比。

文件职责
--------
1. 形状扫描：N（token 数）取 1/8/32/128，H 取 4096，FFN 取 11008/18944
   ——M 取 1 是 Decode 的真实场景，也是收益最大的点，必须有这一行
2. 每种实现测三件事：耗时中位数、**有效带宽**（= 账本字节 / 耗时，用来判断
   离 1.0 TB/s 还有多远）、kernel 数（用 chrome trace 数，与 nsys 口径对齐）
3. 输出 CSV：op,N,H,impl,median_ms,p10_ms,p90_ms,gbps,bytes_mb,kernel_count,speedup

为什么必须报有效带宽而不是只报加速比
------------------------------------
加速比 1.3 倍既可能是「我省了访存」，也可能是「基线写得慢」。把账本字节数
除以耗时得到 GB/s，再与 4090 的 ~1000 GB/s 对照，才能说明赚的是物理带宽，
而不是实现技巧。这也是 docs/roofline_report.md 与本章数据对账的接口。

用法
----
    python -m triton_ops.benchmark                 # 全量
    python -m triton_ops.benchmark --ops rmsnorm   # 只测一个算子
    python -m triton_ops.benchmark --quick         # 少形状、少轮次（冒烟）

TODO
----
[ ] 增加 --compile-mode=max-autotune 对照，量化 autotune 后收益（Triton 3.0 特性）
[ ] 增加 CUDA Graph 包裹后的计时（当前是 eager；图模式下的收益在 vllm_integration 验证）
[ ] 把 kernel 数改成从 nsys 读取（chrome trace 会把 memcpy 也算进来，需过滤）
[ ] 支持 --device-index 多卡选择（当前固定 device 0）

验收标准
--------
- 无 CUDA 时打印 SKIP 并 exit 0（不产生假数据）
- CSV 中每个 (op, N, H) 都有 baseline 与 fused 两行，speedup 只出现在 fused 行
- 有效带宽不超过同卡理论带宽的 105%（超过说明账本口径写错了，要回查）
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from common import io, timing
from common.env import DEFAULT_SEED, collect, set_seed
from triton_ops import reference as R
from triton_ops.rmsnorm_residual import fused_add_rmsnorm
from triton_ops.rope import build_tables, fused_rope
from triton_ops.swiglu import fused_swiglu

DTYPE = torch.float16
DTYPE_BYTES = 2
# 4090 理论 HBM 带宽约 1008 GB/s，仅用于「是否超过物理上限」的越界告警
THEORETICAL_BW_GBPS = 1008.0


KERNEL_CATS = {"kernel", "Kernel", "gpu_memcpy", "gpu_memset"}
CPU_CATS = {"cpu_op", "python_function", "user_annotation", "cuda_runtime",
            "cuda_driver", "RecordFunction", "operator", "gpu_user_annotation"}


def count_kernels(fn) -> Optional[int]:
    """用 chrome trace 数 kernel 数；拿不到就返回 None（写 __FILL__，不写 0）。

    两个坑：
    1. 不同 torch 版本导出的 `cat` 字段不一致（"kernel" / "Kernel" / 空）。
       先按白名单匹配，全不中时退化为「非 CPU 侧事件」，避免把 0 当成结论。
    2. 必须同时开 CPU + CUDA activity，否则退化路径无从区分 CPU/GPU 事件。
    """
    try:
        from torch.profiler import ProfilerActivity, profile

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            fn()
            torch.cuda.synchronize()
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
            path = tf.name
        prof.export_chrome_trace(path)
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        Path(path).unlink(missing_ok=True)

        events = [e for e in data.get("traceEvents", []) if e.get("ph") == "X"]
        n = sum(1 for e in events if str(e.get("cat", "")) in KERNEL_CATS)
        if n == 0:
            n = sum(1 for e in events if str(e.get("cat", "")) not in CPU_CATS)
        if n == 0:
            print("[WARN] trace 里没有可识别的 GPU 事件（cat 字段未知），"
                  "kernel 数写 __FILL__", file=sys.stderr)
            return None
        return n
    except Exception as exc:  # pragma: no cover - profiler 版本差异
        print(f"[WARN] kernel 计数失败（{exc}），该列写 __FILL__", file=sys.stderr)
        return None


def make_cases(n_list: List[int], hidden: int, ffn_list: List[int]):
    """构造 (op, N, H, baseline_fn, fused_fn, ledger) 列表。"""
    cases = []
    for n in n_list:
        x = torch.randn(n, hidden, device="cuda", dtype=DTYPE)
        r = torch.randn(n, hidden, device="cuda", dtype=DTYPE)
        w = torch.randn(hidden, device="cuda", dtype=DTYPE)
        led = R.bytes_add_rmsnorm(n, hidden, DTYPE_BYTES)
        cases.append(("rmsnorm", n, hidden,
                      lambda x=x, r=r, w=w: R.baseline_add_rmsnorm(x, r, w),
                      lambda x=x, r=r, w=w: fused_add_rmsnorm(x, r, w), led))

        heads, head_dim = 28, 128
        cos, sin = build_tables(max_pos=2048, head_dim=head_dim,
                                device="cuda", dtype=DTYPE)
        pos = torch.randint(0, 2048, (n,), device="cuda")
        xr = torch.randn(n, heads, head_dim, device="cuda", dtype=DTYPE)
        led = R.bytes_rope(n, heads, head_dim, DTYPE_BYTES)
        # 注意：cos / sin / pos 必须一起绑成默认参数。
        # Python 的闭包是晚绑定的，只绑 xr 会让所有形状共用最后一次循环的 pos
        # （N=1 时因为维度 1 能广播而侥幸通过，N>=8 立刻报 8 vs 128）。
        cases.append(("rope", n, heads * head_dim,
                      lambda xr=xr, cos=cos, sin=sin, pos=pos: R.baseline_rope(
                          xr, cos.index_select(0, pos), sin.index_select(0, pos)),
                      lambda xr=xr, cos=cos, sin=sin, pos=pos: fused_rope(
                          xr, cos, sin, pos), led))

        for ffn in ffn_list:
            gate = torch.randn(n, ffn, device="cuda", dtype=DTYPE) * 3
            up = torch.randn(n, ffn, device="cuda", dtype=DTYPE)
            led = R.bytes_swiglu(n, ffn, DTYPE_BYTES)
            cases.append((f"swiglu{ffn}", n, ffn,
                          lambda g=gate, u=up: R.baseline_swiglu(g, u),
                          lambda g=gate, u=up: fused_swiglu(g, u), led))
    return cases


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="融合算子 vs PyTorch 串联")
    ap.add_argument("--ops", default="rmsnorm,rope,swiglu",
                    help="逗号分隔：rmsnorm,rope,swiglu")
    ap.add_argument("--n-list", default="1,8,32,128")
    ap.add_argument("--hidden", type=int, default=4096)
    ap.add_argument("--ffn-list", default="11008,18944")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-kernel-count", action="store_true")
    args = ap.parse_args(argv)

    set_seed(args.seed)
    if not torch.cuda.is_available():
        print("[SKIP] 未检测到 CUDA 设备：融合算子性能测试无意义。\n"
              "       正确性可用 `pytest triton_ops/test_precision.py -k reference` 验证。")
        return 0

    n_list = [1, 8] if args.quick else [int(v) for v in args.n_list.split(",")]
    ffn_list = [11008] if args.quick else [int(v) for v in args.ffn_list.split(",")]
    want_ops = {o.strip() for o in args.ops.split(",") if o.strip()}

    cases = [c for c in make_cases(n_list, args.hidden, ffn_list)
             if any(c[0].startswith(o) for o in want_ops)]

    rows: List[Dict[str, Any]] = []

    print(f"GPU={torch.cuda.get_device_name(0)} dtype={DTYPE} "
          f"warmup={args.warmup} iters={args.iters} flush_l2=True")

    # ---- 阶段 1：只做计时 ----
    # 绝不能把 profiler 插在两次 bench 之间：CUPTI 附加与 trace 导出会把 GPU 打回
    # 空闲频率，而单个 case 往往只有十几毫秒，20 次 warmup 不足以把时钟拉回来，
    # 导致下一条 bench 被系统性高估（实测过 rope N=128 从 0.058 ms 变成 0.243 ms，
    # speedup 从 3.0 变成 12.96 —— 假数据）。
    stats: Dict[Tuple[str, int, int, str], Dict[str, Any]] = {}
    for op, n, h, base_fn, fused_fn, led in cases:
        for impl, fn in (("baseline", base_fn), ("fused", fused_fn)):
            stats[(op, n, h, impl)] = timing.bench(
                fn, warmup=args.warmup, iters=args.iters, flush=True)

    # ---- 阶段 2：计时全部结束后，再统一数 kernel ----
    counts: Dict[Tuple[str, int, int, str], Optional[int]] = {}
    for op, n, h, base_fn, fused_fn, led in cases:
        for impl in ("baseline", "fused"):
            counts[(op, n, h, impl)] = None
    if not args.no_kernel_count:
        print("[profiler] 计时已完成，开始统计 kernel 数（每个 case 约 1–2 秒）")
        for op, n, h, base_fn, fused_fn, led in cases:
            for impl, fn in (("baseline", base_fn), ("fused", fused_fn)):
                counts[(op, n, h, impl)] = count_kernels(fn)

    for op, n, h, base_fn, fused_fn, led in cases:
        base_ms = stats[(op, n, h, "baseline")]["median_ms"]
        for impl in ("baseline", "fused"):
            st = stats[(op, n, h, impl)]
            nbytes = led[f"{impl}_total_bytes"]
            gbps = timing.gbytes_per_s(nbytes, st["median_ms"])
            kcount = counts[(op, n, h, impl)]
            rows.append({
                "op": op, "N": n, "H": h, "impl": impl,
                "median_ms": round(st["median_ms"], 5),
                "p10_ms": round(st["p10_ms"], 5),
                "p90_ms": round(st["p90_ms"], 5),
                "gbps": round(gbps, 1),
                "bytes_mb": round(nbytes / 1e6, 3),
                "kernel_count": kcount if kcount is not None else io.FILL,
                "theoretical_reduction": round(led["theoretical_reduction"], 4),
                "speedup": 1.0 if impl == "baseline"
                           else round(base_ms / st["median_ms"], 3),
            })
            if gbps > THEORETICAL_BW_GBPS * 1.05:
                print(f"[WARN] {op} N={n} {impl} 有效带宽 {gbps:.0f} GB/s "
                      f"超过物理上限，账本口径可能有误", file=sys.stderr)

    env = collect(seed=args.seed, extra={"module": "triton_ops.benchmark",
                                         "dtype": str(DTYPE).replace("torch.", "")})
    out = io.write_csv(io.result_path("ops", args.out), rows, env,
                       extra_meta={"warmup": args.warmup, "iters": args.iters,
                                   "flush_l2": True})
    print(f"\n写出 {out}\n")
    print("| op | N | H | impl | median_ms | GB/s | kernels | speedup |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['op']} | {r['N']} | {r['H']} | {r['impl']} | {r['median_ms']} "
              f"| {r['gbps']} | {r['kernel_count']} | {r['speedup']} |")
    print("\n判读：若 fused 的 GB/s 明显高于 baseline，收益来自访存下降；"
          "若两者接近而 speedup>1，收益来自 launch 数下降（去 nsys 数 kernel 验证）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
