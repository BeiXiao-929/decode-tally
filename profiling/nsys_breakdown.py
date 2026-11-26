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
    # 3) 拆解
    python -m profiling.nsys_breakdown --stats-csv profiling/raw/kern_sum.csv \
        --trace-csv profiling/raw/gpu_trace.csv
    # 4) 没有采集也能验证解析逻辑
    python -m profiling.nsys_breakdown --demo

TODO
----
[ ] 支持 NVTX range 过滤（只统计 decode 段，排除 prefill 与加载）
[ ] 从 cuda_gpu_trace 计算「CPU 发射间隔」的分布（当前只算空闲率）
[ ] 支持多次采集的批量对比（--baseline a.csv --fused b.csv 出 delta 表）
[ ] 自动识别 decode forward 边界（按 attention kernel 的出现周期切窗）

验收标准
--------
- --demo 无需任何文件即可跑通，输出类别占比合计 100%±0.1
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


def classify(name: str) -> str:
    low = name.lower()
    for label, pattern in RULES:
        if re.search(pattern, low):
            return label
    return "other"


def _read_nsys_csv(path: Path) -> List[Dict[str, str]]:
    """容错读取 nsys stats 的 CSV。

    nsys 会在正文前写几行元信息（Generate Time / Report Name ...），
    不同版本行数与列名都不一样，所以这里扫描到含 "Name" 的表头为止。
    """
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    header_idx = None
    for i, line in enumerate(lines[:40]):
        if "Name" in line and ("Time" in line or "Duration" in line or "Total" in line):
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


def aggregate(kernels: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """按类别聚合。kernels: [{name, total_ns, instances}]"""
    total_ns = sum(k["total_ns"] for k in kernels) or 1.0
    buckets: Dict[str, Dict[str, Any]] = {}
    for k in kernels:
        label = classify(k["name"])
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


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="nsys 时间轴拆解")
    ap.add_argument("--stats-csv", default="profiling/raw/kern_sum.csv")
    ap.add_argument("--trace-csv", default="", help="可选：cuda_gpu_trace 的 CSV，用于算空闲率")
    ap.add_argument("--out", default="results")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--demo", action="store_true", help="用合成数据验证解析逻辑")
    args = ap.parse_args(argv)

    if args.demo:
        kernels = demo_kernels()
        idle = None
    else:
        path = Path(args.stats_csv)
        if not path.exists():
            print(f"[SKIP] 找不到 {path}。先按 README 里的 nsys 命令采集，"
                  f"或用 --demo 验证解析逻辑。")
            return 0
        raw = _read_nsys_csv(path)
        kernels = []
        for r in raw:
            total = _num(r, "Total Time", "Total Time (ns)") or 0.0
            inst = _num(r, "Instances") or 1
            name = next((r[k] for k in r if k.strip() == "Name"), "unknown")
            kernels.append({"name": name, "total_ns": total, "instances": int(inst)})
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

    top = sorted(kernels, key=lambda k: -k["total_ns"])[:args.top]
    top_rows = [{"rank": i + 1, "kernel": k["name"][:80],
                 "total_ms": round(k["total_ns"] / 1e6, 4),
                 "instances": k["instances"]} for i, k in enumerate(top)]

    env = collect(extra={"module": "profiling.nsys_breakdown",
                         "source": "demo" if args.demo else Path(args.stats_csv).name})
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
