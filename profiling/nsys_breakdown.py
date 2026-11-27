"""profiling/nsys_breakdown.py —— nsys 时间轴拆解（回答「哪里慢」）。

文件职责
--------
把 `nsys stats` 的 CSV 变成一张按类别聚合的拆解表，类别固定为：
    norm / rope / swiglu / elementwise / gemm / attention / nccl / memcpy / other

输出五件事（对应设计文档 6.1 的 timeline 拆解口径）：
    1. 每类 kernel 的发射次数与总时长占比
    2. 单 kernel 平均时长（融合后**上升是正常的**，要看占比而不是均值）
    3. Elementwise 类总耗时占比（预期下降 20% 以上）
    4. GPU 空闲率（需要 cuda_gpu_trace，给不出就写 __FILL__）
    5. 热点 kernel Top-20

为什么不直接看 nsys GUI
-----------------------
GUI 适合定位单点，不适合做「前后两次采集的对比表」。归因报告要的是
可复现的数字，所以必须落成 CSV + Markdown，且两次采集用同一套分类规则。

用法
----
    # 1) 采集（示例，vLLM 场景用 cudaProfilerApi 限定范围，避免抓到整个加载过程）
    nsys profile -o profiling/raw/decode -t cuda,nvtx --capture-range=cudaProfilerApi \
        python -m benchmarks.baseline_matrix --model $MODEL_PATH --batches 1
    # 2) 统计
    nsys stats --report cuda_gpu_kern_sum --format csv profiling/raw/decode.nsys-rep \
        > profiling/raw/kern_sum.csv
    nsys stats --report cuda_gpu_trace --format csv profiling/raw/decode.nsys-rep \
        > profiling/raw/gpu_trace.csv
    # 3) 拆解（GPU kernel 报告可用时）
    python -m profiling.nsys_breakdown --stats-csv profiling/raw/kern_sum.csv \
        --trace-csv profiling/raw/gpu_trace.csv
    # 4) WSL2 替代路径：CUPTI 不报 kernel 活动时，用 cuda_api_sum 统计发射次数与耗时
    nsys stats --report cuda_api_sum --format csv profiling/raw/decode.nsys-rep \
        > profiling/raw/api_sum.csv
    python -m profiling.nsys_breakdown --api-csv profiling/raw/api_sum.csv --tokens 128
    # 5) 单请求 vs 连续批处理（或基线 vs 融合）并排对比
    python -m profiling.nsys_breakdown --stats-csv single_kern.csv --compare-stats cb_kern.csv
    python -m profiling.nsys_breakdown --api-csv single_api.csv --compare-api cb_api.csv
    # 6) 没有采集也能验证解析逻辑
    python -m profiling.nsys_breakdown --demo
    python -m profiling.nsys_breakdown --demo-api

TODO
----
[ ] 支持 NVTX range 过滤（只统计 decode 段，排除 prefill 与加载）
[ ] 从 cuda_gpu_trace 计算「CPU 发射间隔」的分布（当前只算空闲率）
[x] 支持多次采集的批量对比（--compare-stats / --compare-api 出 delta 表）
[x] 支持 WSL2 替代路径 cuda_api_sum 解析（--api-csv，汇总 Runtime + Driver launch）
[ ] 自动识别 decode forward 边界（按 attention kernel 的出现周期切窗）

验收标准
--------
- --demo 与 --demo-api 无需任何文件即可跑通，输出类别占比合计 100%±0.1
- 真实 CSV 的列名变化（nsys 版本差异）不导致崩溃，缺列时降级并告警
- 输出的 Markdown 表可直接粘进 profiling/attribution_report.md
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from common import io
from common.env import collect

# 分类规则：顺序敏感（先匹配到的类别生效）
RULES: List[Tuple[str, str]] = [
    ("nccl", r"(nccl|all_?reduce|all_?gather|reduce_?scatter|alltoall)"),
    ("memcpy", r"(memcpy|memset|Memcpy)"),
    ("attention", r"(flash|attn|attention|fmha|paged)"),
    ("gemm", r"(gemm|sgemm|matmul|cutlass|cublas)"),
    ("rope", r"(rotary|rope)"),
    ("norm", r"(rms_?norm|layer_?norm|layernorm|fused_add_rms)"),
    ("swiglu", r"(swiglu|silu|swish)"),
    ("elementwise", r"(elementwise|vectorized_elementwise|binary_op|unary_op|"
                    r"add_kernel|mul_kernel|copy_kernel|index|fill|convert)"),
]

# CUDA API 分类规则（WSL2 下 CUPTI 不上报 kernel 时，用 API 层统计发射与同步开销）
API_RULES: List[Tuple[str, str]] = [
    ("launch_runtime", r"cudaLaunchKernel"),
    ("launch_driver", r"cuLaunchKernel"),
    ("graph_launch", r"cudaGraphLaunch|cuGraphLaunch"),
    ("graph_capture", r"StreamBeginCapture|StreamEndCapture|GraphInstantiate"),
    ("memcpy_api", r"cudaMemcpy|cuMemcpy|cudaMemset|cuMemset"),
    ("sync", r"Synchronize|cudaEventQuery|cuEventSynchronize"),
]


def classify(name: str) -> str:
    low = name.lower()
    for label, pattern in RULES:
        if re.search(pattern, low):
            return label
    return "other"


def classify_api(name: str) -> str:
    for label, pattern in API_RULES:
        if re.search(pattern, name, re.IGNORECASE):
            return label
    return "other_api"


def _read_nsys_csv(path: Path) -> List[Dict[str, str]]:
    """容错读取 nsys stats 的 CSV。

    nsys 会在正文前写几行元信息（Generate Time / Report Name ...），
    不同版本行数与列名都不一样，所以这里扫描到含 "Name" 的表头为止。
    """
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    header_idx = None
    for i, line in enumerate(lines[:40]):
        if "Name" in line and ("Time" in line or "Duration" in line or "Total" in line or "Calls" in line):
            header_idx = i
            break
    if header_idx is None:
        raise ValueError(f"{path} 中找不到 nsys stats 表头，请确认用的是 --format csv")
    reader = csv.DictReader(lines[header_idx:])
    rows = []
    for r in reader:
        if not r or not r.get("Name"):
            continue
        rows.append({(k or "").strip(): (v or "").strip() for k, v in r.items()})
    return rows


def _num(row: Dict[str, str], *keys: str) -> Optional[float]:
    for k in keys:
        for actual in row:
            if actual.lower().startswith(k.lower()):
                raw = row[actual].replace(",", "")
                try:
                    return float(raw)
                except ValueError:
                    continue
    return None


def load_stats_rows(path: Path) -> List[Dict[str, Any]]:
    """把 kern_sum 或 api_sum CSV 转成统一结构 [{name, total_ns, instances}]。"""
    raw = _read_nsys_csv(path)
    items: List[Dict[str, Any]] = []
    for r in raw:
        total = _num(r, "Total Time", "Total Time (ns)") or 0.0
        inst = _num(r, "Instances", "Num Calls", "Calls") or 1
        name = next((r[k] for k in r if k.strip() == "Name"), "unknown")
        items.append({"name": name, "total_ns": total, "instances": int(inst)})
    return items


def aggregate(kernels: List[Dict[str, Any]], classifier=classify) -> List[Dict[str, Any]]:
    """按类别聚合。kernels: [{name, total_ns, instances}]"""
    total_ns = sum(k["total_ns"] for k in kernels) or 1.0
    buckets: Dict[str, Dict[str, Any]] = {}
    for k in kernels:
        label = classifier(k["name"])
        b = buckets.setdefault(label, {"category": label, "total_ns": 0.0,
                                       "instances": 0})
        b["total_ns"] += k["total_ns"]
        b["instances"] += k["instances"]

    rows = []
    for label, b in sorted(buckets.items(), key=lambda kv: -kv[1]["total_ns"]):
        inst = b["instances"] or 1
        rows.append({
            "category": label,
            "instances": b["instances"],
            "total_ms": round(b["total_ns"] / 1e6, 4),
            "share_pct": round(b["total_ns"] / total_ns * 100, 2),
            "avg_us": round(b["total_ns"] / inst / 1e3, 3),
        })
    return rows


def summarize_api(api_items: List[Dict[str, Any]], tokens: int = 0) -> Dict[str, Any]:
    """汇总 CUDA API 层发射次数（Runtime + Driver + GraphLaunch 必须相加）。"""
    rows = aggregate(api_items, classifier=classify_api)
    by_cat = {r["category"]: r for r in rows}
    launch_calls = sum(
        by_cat.get(c, {}).get("instances", 0)
        for c in ("launch_runtime", "launch_driver", "graph_launch")
    )
    sync_calls = by_cat.get("sync", {}).get("instances", 0)
    total_ms = sum(r["total_ms"] for r in rows)
    return {
        "rows": rows,
        "launch_calls": launch_calls,
        "launch_runtime_calls": by_cat.get("launch_runtime", {}).get("instances", 0),
        "launch_driver_calls": by_cat.get("launch_driver", {}).get("instances", 0),
        "graph_launch_calls": by_cat.get("graph_launch", {}).get("instances", 0),
        "sync_calls": sync_calls,
        "launches_per_token": round(launch_calls / tokens, 2) if tokens > 0 else io.FILL,
        "total_api_ms": round(total_ms, 4),
    }


def compare_breakdowns(
    base_rows: List[Dict[str, Any]],
    target_rows: List[Dict[str, Any]],
    base_label: str = "baseline",
    target_label: str = "target",
) -> List[Dict[str, Any]]:
    """并排对比两份 breakdown（单请求 vs 连续批处理，或基线 vs 融合）。"""
    b_map = {r["category"]: r for r in base_rows}
    t_map = {r["category"]: r for r in target_rows}
    cats = list(b_map) + [c for c in t_map if c not in b_map]
    out: List[Dict[str, Any]] = []
    for cat in cats:
        b = b_map.get(cat, {})
        t = t_map.get(cat, {})
        b_ms = float(b.get("total_ms", 0.0))
        t_ms = float(t.get("total_ms", 0.0))
        b_inst = int(b.get("instances", 0))
        t_inst = int(t.get("instances", 0))
        b_sh = float(b.get("share_pct", 0.0))
        t_sh = float(t.get("share_pct", 0.0))
        delta_pct = round((t_ms - b_ms) / b_ms * 100, 2) if b_ms > 0 else io.FILL
        out.append({
            "category": cat,
            f"{base_label}_instances": b_inst,
            f"{target_label}_instances": t_inst,
            "delta_instances": t_inst - b_inst,
            f"{base_label}_ms": round(b_ms, 4),
            f"{target_label}_ms": round(t_ms, 4),
            "delta_ms": round(t_ms - b_ms, 4),
            "delta_pct": delta_pct,
            f"{base_label}_share_pct": round(b_sh, 2),
            f"{target_label}_share_pct": round(t_sh, 2),
            "delta_share_pp": round(t_sh - b_sh, 2),
        })
    return out


def gpu_idle_pct(trace_rows: List[Dict[str, str]]) -> Tuple[Optional[float], Optional[float]]:
    """从 cuda_gpu_trace 计算 GPU 忙碌率与空闲率（区间并集）。"""
    intervals: List[Tuple[float, float]] = []
    for r in trace_rows:
        start = _num(r, "Start")
        dur = _num(r, "Duration")
        if start is None or dur is None or dur <= 0:
            continue
        intervals.append((start, start + dur))
    if not intervals:
        return None, None
    intervals.sort()
    merged: List[List[float]] = [list(intervals[0])]
    for s, e in intervals[1:]:
        if s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    span = merged[-1][1] - merged[0][0]
    busy = sum(e - s for s, e in merged)
    if span <= 0:
        return None, None
    return round(busy / span * 100, 2), round((1 - busy / span) * 100, 2)


def demo_kernels() -> List[Dict[str, Any]]:
    """合成一份「融合前」的 kernel 清单，用于验证解析与分类逻辑。"""
    spec = [
        ("void at::native::vectorized_elementwise_kernel<4, add>", 1_200_000, 56),
        ("void at::native::vectorized_elementwise_kernel<8, mul>", 900_000, 56),
        ("rms_norm_kernel", 1_500_000, 28),
        ("fused_add_rmsnorm_kernel", 0, 0),
        ("flash_fwd_kernel", 4_000_000, 28),
        ("cutlass::gemm::device::Gemm", 6_000_000, 56),
        ("rotary_embedding_kernel", 300_000, 28),
        ("ncclKernel_AllReduce", 800_000, 28),
        ("cudaMemcpyAsync", 200_000, 14),
    ]
    return [{"name": n, "total_ns": t, "instances": c} for n, t, c in spec if c]


def demo_api_calls() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """合成「单请求 vs 连续批处理」的 cuda_api_sum 样本，用于无卡验证对比链路。"""
    single = [
        {"name": "cudaLaunchKernel", "total_ns": 1_950_000, "instances": 750},
        {"name": "cuLaunchKernel", "total_ns": 620_000, "instances": 250},
        {"name": "cudaStreamSynchronize", "total_ns": 14_200_000, "instances": 128},
        {"name": "cudaMemcpyAsync", "total_ns": 180_000, "instances": 64},
    ]
    continuous_batch = [
        {"name": "cudaLaunchKernel", "total_ns": 2_100_000, "instances": 780},
        {"name": "cuLaunchKernel", "total_ns": 640_000, "instances": 260},
        {"name": "cudaGraphLaunch", "total_ns": 190_000, "instances": 128},
        {"name": "cudaStreamSynchronize", "total_ns": 3_400_000, "instances": 32},
        {"name": "cudaMemcpyAsync", "total_ns": 210_000, "instances": 70},
    ]
    return single, continuous_batch


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="nsys 时间轴与 API 层拆解")
    ap.add_argument("--stats-csv", default="profiling/raw/kern_sum.csv")
    ap.add_argument("--trace-csv", default="", help="可选：cuda_gpu_trace 的 CSV，用于算空闲率")
    ap.add_argument("--compare-stats", default="", help="可选：对比组 cuda_gpu_kern_sum CSV")
    ap.add_argument("--api-csv", default="", help="WSL2 替代路径：cuda_api_sum CSV")
    ap.add_argument("--compare-api", default="", help="可选：对比组 cuda_api_sum CSV")
    ap.add_argument("--tokens", type=int, default=0, help="本次采集生成的总 token 数（用于算 launches/token）")
    ap.add_argument("--base-label", default="baseline")
    ap.add_argument("--target-label", default="target")
    ap.add_argument("--out", default="results")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--demo", action="store_true", help="用合成 kernel 数据验证解析逻辑")
    ap.add_argument("--demo-api", action="store_true", help="用合成 API 数据验证单请求 vs 连续批处理对比")
    args = ap.parse_args(argv)

    if args.demo_api or args.api_csv:
        if args.demo_api:
            base_items, tgt_items = demo_api_calls()
            src_desc = "demo_api"
        else:
            api_path = Path(args.api_csv)
            if not api_path.exists():
                print(f"[SKIP] 找不到 {api_path}。用 nsys stats --report cuda_api_sum --format csv 导出。")
                return 0
            base_items = load_stats_rows(api_path)
            tgt_items = None
            if args.compare_api:
                cmp_path = Path(args.compare_api)
                if not cmp_path.exists():
                    print(f"[SKIP] 找不到对比文件 {cmp_path}")
                    return 0
                tgt_items = load_stats_rows(cmp_path)
            src_desc = api_path.name

        b_sum = summarize_api(base_items, tokens=args.tokens)
        env = collect(extra={"module": "profiling.nsys_breakdown", "mode": "cuda_api_sum", "source": src_desc})
        if tgt_items is not None:
            t_sum = summarize_api(tgt_items, tokens=args.tokens)
            cmp_rows = compare_breakdowns(b_sum["rows"], t_sum["rows"], args.base_label, args.target_label)
            out = io.result_path("nsys_api_compare", args.out)
            meta = {
                f"{args.base_label}_launches": b_sum["launch_calls"],
                f"{args.target_label}_launches": t_sum["launch_calls"],
                f"{args.base_label}_sync_calls": b_sum["sync_calls"],
                f"{args.target_label}_sync_calls": t_sum["sync_calls"],
            }
            io.write_csv(out, cmp_rows, env, extra_meta=meta)
            md = io.write_markdown(
                Path(args.out) / (out.stem + ".md"),
                f"nsys CUDA API 对比（{args.base_label} vs {args.target_label}）",
                cmp_rows, env,
                note=(f"{args.base_label} 总 launch {b_sum['launch_calls']} 次，"
                      f"{args.target_label} 总 launch {t_sum['launch_calls']} 次；"
                      f"sync 次数 {b_sum['sync_calls']} → {t_sum['sync_calls']}。"),
            )
            print(f"API launch：{args.base_label}={b_sum['launch_calls']} vs {args.target_label}={t_sum['launch_calls']}")
            print(f"写出 {out}\n写出 {md}")
            return 0

        out = io.result_path("nsys_api", args.out)
        meta = {k: v for k, v in b_sum.items() if k != "rows"}
        io.write_csv(out, b_sum["rows"], env, extra_meta=meta)
        md = io.write_markdown(
            Path(args.out) / (out.stem + ".md"),
            "nsys CUDA API 发射拆解",
            b_sum["rows"], env,
            note=(f"总 launch {b_sum['launch_calls']} 次（Runtime {b_sum['launch_runtime_calls']} + "
                  f"Driver {b_sum['launch_driver_calls']} + Graph {b_sum['graph_launch_calls']}），"
                  f"launches/token = {b_sum['launches_per_token']}，总 API 耗时 {b_sum['total_api_ms']} ms。"),
        )
        print(f"总 launch {b_sum['launch_calls']} 次（launches/token={b_sum['launches_per_token']}）")
        print(f"写出 {out}\n写出 {md}")
        return 0

    if args.demo:
        kernels = demo_kernels()
        idle = None
    else:
        path = Path(args.stats_csv)
        if not path.exists():
            print(f"[SKIP] 找不到 {path}。先按 README 里的 nsys 命令采集，"
                  f"或用 --demo / --demo-api 验证解析逻辑。")
            return 0
        kernels = load_stats_rows(path)
        idle = None
        if args.trace_csv and Path(args.trace_csv).exists():
            busy, idle = gpu_idle_pct(_read_nsys_csv(Path(args.trace_csv)))

    rows = aggregate(kernels)
    total_share = sum(r["share_pct"] for r in rows)

    total_kernels = sum(k["instances"] for k in kernels)
    total_ms = sum(k["total_ns"] for k in kernels) / 1e6
    summary = {
        "total_kernel_launches": total_kernels,
        "total_gpu_ms": round(total_ms, 4),
        "avg_kernel_us": round(total_ms * 1e3 / max(total_kernels, 1), 3),
        "elementwise_share_pct": next((r["share_pct"] for r in rows
                                      if r["category"] == "elementwise"), 0.0),
        "gpu_idle_pct": idle if idle is not None else io.FILL,
    }

    env = collect(extra={"module": "profiling.nsys_breakdown",
                         "source": "demo" if args.demo else Path(args.stats_csv).name})

    if args.compare_stats and not args.demo:
        cmp_path = Path(args.compare_stats)
        if not cmp_path.exists():
            print(f"[SKIP] 找不到对比文件 {cmp_path}")
            return 0
        tgt_kernels = load_stats_rows(cmp_path)
        tgt_rows = aggregate(tgt_kernels)
        cmp_rows = compare_breakdowns(rows, tgt_rows, args.base_label, args.target_label)
        out = io.result_path("nsys_compare", args.out)
        io.write_csv(out, cmp_rows, env, extra_meta=summary)
        md = io.write_markdown(
            Path(args.out) / (out.stem + ".md"),
            f"nsys 时间轴对比（{args.base_label} vs {args.target_label}）",
            cmp_rows, env,
            note=f"总时长 {total_ms:.3f} ms → {sum(k['total_ns'] for k in tgt_kernels) / 1e6:.3f} ms。",
        )
        print(f"写出 {out}\n写出 {md}")
        return 0

    out = io.result_path("nsys_breakdown", args.out)
    io.write_csv(out, rows, env, extra_meta=summary)
    md = io.write_markdown(
        Path(args.out) / (out.stem + ".md"),
        "nsys 时间轴拆解",
        rows,
        env,
        note=(f"总 kernel 数 {total_kernels}，GPU 总时长 {total_ms:.3f} ms，"
              f"单 kernel 平均 {summary['avg_kernel_us']} us，"
              f"Elementwise 占比 {summary['elementwise_share_pct']}%，"
              f"GPU 空闲率 {summary['gpu_idle_pct']}%。"),
    )

    print(f"类别占比合计 {total_share:.2f}%（应为 100）")
    print(f"总 kernel 数 {total_kernels}，GPU 总时长 {total_ms:.3f} ms")
    print(f"Elementwise 占比 {summary['elementwise_share_pct']}%"
          f"（融合后预期下降 20% 以上）")
    print(f"GPU 空闲率 {summary['gpu_idle_pct']}")
    print(f"\n写出 {out}\n写出 {md}")
    print("\n判读提醒：融合后「单 kernel 平均时长上升」是正常现象——"
          "调度开销被摊薄，不要误判为变慢。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
