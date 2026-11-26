"""profiling/ncu_analysis.py —— ncu 面板解析与前后对比（回答「为什么慢」）。

文件职责
--------
1. 解析 `ncu --csv --page raw` 的产物（每个 kernel 每个指标一行）
2. 抽取决策所需的 6 个指标，聚合成「一 kernel 一行」的宽表
3. 给定 baseline 与 fused 两份采集，自动算出 delta 并给出**物理判读**
4. 落 CSV + Markdown，供 attribution_report.md 直接引用

为什么只看 6 个指标
-------------------
ncu 有上千个计数器，全采会因重放次数过多把一次采集拖到分钟级，且信息过载。
这 6 个足以回答「是不是带宽问题 → 访存总量有没有降 → 等内存的时间有没有降」：

    gpu__time_duration.sum                kernel 时长
    dram__bytes.sum                       DRAM 读写字节数
    dram__throughput.avg.pct...           显存吞吐占峰值百分比
    sm__throughput.avg.pct...             SM 吞吐占峰值百分比
    ...long_scoreboard_per_warp_active    等全局内存的时间占比
    ...bank_conflicts...shared_op_ld.sum  共享内存 bank conflict 次数

判读规则（写进报告，避免套别人的结论）
------------------------------------
- 两个 throughput 都 < 60% → 延迟/占用率问题，不是带宽问题
- dram 吞吐升 + long_scoreboard 降 → 访存总量下降，结论可写「省带宽」
- dram 吞吐升 + long_scoreboard 不降 → 收益来自访存合并，结论要改写
- bank conflict 计数百万级 → 加 padding，这是 V8 的验证点

用法
----
    python -m profiling.ncu_analysis --csv profiling/raw/ncu_v8_warp_tiling.csv
    python -m profiling.ncu_analysis --baseline a.csv --fused b.csv
    python -m profiling.ncu_analysis --demo

TODO
----
[ ] 支持多个 kernel 的并排对比（当前按 kernel 分别出表）
[ ] 增加 --section 过滤，只保留 SpeedOfLight 的两个百分比做趋势图
[ ] 直接从 .ncu-rep 导入（当前依赖先 `ncu --import ... --csv`）
[ ] 把「指标缺失」与「指标为 0」区分开（某些 arch 不支持部分计数器）

验收标准
--------
- --demo 输出含 6 个指标的完整表，且能给出至少一条判读结论
- 真实 CSV 缺某指标时该行为 __FILL__ 并告警，不中断
- baseline/fused 两列的 delta 计算方向统一为 (fused - baseline) / baseline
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

# 指标名 -> (展示名, 单位, 越大越好?)
METRICS: Dict[str, Tuple[str, str, Optional[bool]]] = {
    "gpu__time_duration.sum": ("duration", "us", False),
    "dram__bytes.sum": ("dram_bytes", "byte", False),
    "dram__throughput.avg.pct_of_peak_sustained_elapsed": ("dram_pct", "%", True),
    "sm__throughput.avg.pct_of_peak_sustained_elapsed": ("sm_pct", "%", True),
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct": ("long_sb_pct", "%", False),
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum": ("bank_conflict", "count", False),
}

# 允许前缀匹配（不同 ncu 版本的指标后缀偶有差异）
SYNONYMS = {
    "dram__throughput": "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__throughput": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "long_scoreboard": "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    "bank_conflicts": "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
}


def _match_metric(raw: str) -> Optional[str]:
    raw = raw.strip()
    if raw in METRICS:
        return raw
    for cand in METRICS:
        if raw.startswith(cand.split(".avg")[0].split(".sum")[0]):
            return cand
    for k, v in SYNONYMS.items():
        if raw.startswith(k):
            return v
    if "long_scoreboard" in raw:
        return SYNONYMS["long_scoreboard"]
    return None


def parse_ncu_csv(path: Path) -> Dict[str, Dict[str, Dict[str, float]]]:
    """返回 {kernel_name: {metric_key: {"value":..., "unit":...}}}（多次 launch 取均值）。"""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    header_idx = None
    for i, line in enumerate(lines[:60]):
        if "Metric Name" in line and "Metric Value" in line:
            header_idx = i
            break
    if header_idx is None:
        raise ValueError(f"{path} 中找不到 'Metric Name'/'Metric Value' 表头；"
                         "请确认用的是 ncu --csv --page raw")
    reader = csv.DictReader(lines[header_idx:])
    acc: Dict[str, Dict[str, List[float]]] = {}
    units: Dict[str, str] = {}
    for row in reader:
        if not row:
            continue
        name = (row.get("Kernel Name") or row.get("Function Name") or "unknown").strip()
        metric = _match_metric(row.get("Metric Name") or "")
        if metric is None:
            continue
        val = (row.get("Metric Value") or "").replace(",", "").strip()
        try:
            v = float(val)
        except ValueError:
            continue
        acc.setdefault(name, {}).setdefault(metric, []).append(v)
        units[metric] = (row.get("Metric Unit") or "").strip()

    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for name, metrics in acc.items():
        out[name] = {}
        for m, vals in metrics.items():
            out[name][m] = {"value": sum(vals) / len(vals), "unit": units.get(m, "")}
    return out


def to_rows(parsed: Dict[str, Dict[str, Dict[str, float]]]) -> List[Dict[str, Any]]:
    rows = []
    for kernel, metrics in parsed.items():
        row: Dict[str, Any] = {"kernel": kernel[:60]}
        for metric, (label, unit, _) in METRICS.items():
            v = metrics.get(metric)
            row[label] = round(v["value"], 4) if v else io.FILL
        rows.append(row)
    return rows


def compare(base: Dict[str, Any], fused: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[str]]:
    rows, notes = [], []
    for metric, (label, unit, higher_better) in METRICS.items():
        b = base.get(metric, {}).get("value")
        f = fused.get(metric, {}).get("value")
        delta = ((f - b) / b * 100) if (b not in (None, 0) and f is not None) else None
        rows.append({
            "metric": label,
            "unit": unit,
            "baseline": round(b, 4) if b is not None else io.FILL,
            "fused": round(f, 4) if f is not None else io.FILL,
            "delta_pct": round(delta, 2) if delta is not None else io.FILL,
        })

    def get(label: str):
        return next((r for r in rows if r["metric"] == label), None)

    dram, sm = get("dram_pct"), get("sm_pct")
    lsb, bank = get("long_sb_pct"), get("bank_conflict")

    if dram and sm and dram["fused"] != io.FILL and sm["fused"] != io.FILL:
        if dram["fused"] < 60 and sm["fused"] < 60:
            notes.append("两个 throughput 都低于 60%：瓶颈是延迟或占用率，不是带宽——"
                         "优先查 occupancy 与长依赖，不要继续调 tile。")
    if lsb and lsb["delta_pct"] != io.FILL:
        if lsb["delta_pct"] < -10:
            notes.append(f"long_scoreboard 下降 {abs(lsb['delta_pct']):.1f}%："
                         "等全局内存的时间变少，支持「访存总量下降」的结论。")
        else:
            notes.append("long_scoreboard 未明显下降：若 dram 吞吐同时上升，"
                         "收益来自访存合并而非总量下降，报告结论需相应改写。")
    if bank and bank["fused"] != io.FILL and isinstance(bank["fused"], (int, float)):
        if bank["fused"] > 100_000:
            notes.append(f"bank conflict 仍为 {bank['fused']:.0f} 次量级："
                         "SMEM padding 未生效或未覆盖该形状。")
        else:
            notes.append(f"bank conflict 已降到 {bank['fused']:.0f} 次量级：padding 生效。")
    if not notes:
        notes.append("指标不足，无法给出判读：先确认 ncu 采集是否包含目标 kernel。")
    return rows, notes


def demo() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    def mk(duration, bytes_, dram, sm, lsb, bank):
        return {
            "gpu__time_duration.sum": {"value": duration, "unit": "us"},
            "dram__bytes.sum": {"value": bytes_, "unit": "byte"},
            "dram__throughput.avg.pct_of_peak_sustained_elapsed": {"value": dram, "unit": "%"},
            "sm__throughput.avg.pct_of_peak_sustained_elapsed": {"value": sm, "unit": "%"},
            "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct": {"value": lsb, "unit": "%"},
            "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum": {"value": bank, "unit": "count"},
        }
    # 数值仅为演示解析流程，不是任何真实测量
    base = {"vectorized_elementwise_kernel": mk(41.2, 3.2e7, 62.0, 30.0, 48.0, 0)}
    fused = {"fused_add_rmsnorm_kernel": mk(28.7, 2.1e7, 71.0, 35.0, 33.0, 0)}
    return base, fused


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="ncu 指标解析与对比")
    ap.add_argument("--csv", default="", help="单个采集文件（只出汇总表）")
    ap.add_argument("--baseline", default="", help="优化前采集")
    ap.add_argument("--fused", default="", help="优化后采集")
    ap.add_argument("--out", default="results")
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args(argv)

    if args.demo:
        base, fused = demo()
        rows, notes = compare(
            base[list(base)[0]], fused[list(fused)[0]])
        env = collect(extra={"module": "profiling.ncu_analysis", "source": "demo"})
        md = io.write_markdown(Path(args.out) / "ncu_demo.md",
                               "ncu 对比（演示数据）", rows, env,
                               note="\n".join(f"- {n}" for n in notes))
        print(f"写出 {md}\n")
        for n in notes:
            print(f"- {n}")
        return 0

    if args.baseline and args.fused:
        b_path, f_path = Path(args.baseline), Path(args.fused)
        if not (b_path.exists() and f_path.exists()):
            print("[SKIP] 采集文件不存在。先跑 bash cuda_gemm/ncu_collect.sh")
            return 0
        b = parse_ncu_csv(b_path)
        f = parse_ncu_csv(f_path)
        if not b or not f:
            print("[FAIL] 解析结果为空：检查 ncu 是否真的采到了目标 kernel"
                  "（--kernel-name 过滤过严会一个都不匹配）", file=sys.stderr)
            return 1
        b_name = next(iter(b))
        f_name = next(iter(f))
        rows, notes = compare(b[b_name], f[f_name])
        env = collect(extra={"module": "profiling.ncu_analysis",
                             "baseline": b_path.name, "fused": f_path.name})
        out = io.result_path("ncu_compare", args.out)
        io.write_csv(out, rows, env, extra_meta={"baseline_kernel": b_name,
                                                 "fused_kernel": f_name})
        md = io.write_markdown(Path(args.out) / (out.stem + ".md"),
                               "ncu 前后对比", rows, env,
                               note="\n".join(f"- {n}" for n in notes))
        print(f"baseline={b_name}\nfused={f_name}\n")
        for n in notes:
            print(f"- {n}")
        print(f"\n写出 {out}\n写出 {md}")
        return 0

    if args.csv:
        path = Path(args.csv)
        if not path.exists():
            print(f"[SKIP] 找不到 {path}")
            return 0
        parsed = parse_ncu_csv(path)
        rows = to_rows(parsed)
        env = collect(extra={"module": "profiling.ncu_analysis",
                             "source": path.name})
        out = io.write_csv(io.result_path("ncu_summary", args.out), rows, env)
        print(f"解析到 {len(parsed)} 个 kernel，写出 {out}")
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
