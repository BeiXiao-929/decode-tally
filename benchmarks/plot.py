"""benchmarks/plot.py —— 把 results/ 下的 CSV 画成报告用的图。

文件职责
--------
一张总览图 + 三张分图：
    results/fig_gemm.png   八版 SGEMM 的 GFLOPS 与 cuBLAS 比例（只画可信尺寸）
    results/fig_ops.png    三个融合算子的加速比随 N 变化（验证「小 batch 收益最大」）
    results/fig_serve.png  TPOT / 吞吐随并发变化（验证「收益随 batch 收窄」）
    results/fig_overview.png  2x2 总览（README 首屏用这张），四个面板直接重绘，不拼贴

约定
----
- 只读 CSV，不重跑实验；缺数据的分图跳过并在图上写 "no data"，不画假点
- 每张图脚注写环境指纹（GPU 型号 / torch / cuda / 源 CSV），否则图不可引用
- __FILL__ 视为缺失：转成 NaN 后自动断线，避免把占位符当 0 画出来
- SGEMM 只画 2048³：512³ 的 block 数不足 24 个 SM、1024³ 个别行 spread 到 36%，
  画上去只会让人比较不可比的点

为什么要英文字符串
------------------
matplotlib 默认字体（DejaVu Sans）没有中文字形，中文会渲染成方框（tofu）。
本机没装中文字体，硬写中文的图在 GitHub 上是不可读的——所以图内的文字一律英文，
中文解释留在 README 与 docs/ 里（那些地方有正确的字体栈）。

TODO
----
[ ] 增加 nsys 拆解图（kernel 数 / Elementwise 占比随 batch 变化），需 profiling 先跑
[ ] 增加 ncu 对比条形图（dram 吞吐、long_scoreboard 前后对比）
[ ] 支持 --theme paper（白底、字号加大）用于简历附图

验收标准
--------
- results/ 为空时脚本 exit 0 并提示「先跑 make bench-gemm / bench-ops」
- 生成的 PNG 中不出现 __FILL__ 字样（缺失值不落图）
- 同一份 CSV 重复出图逐像素一致（无随机性）
- 图内不出现方框（tofu）：只用 ASCII 与西文
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

import matplotlib

matplotlib.use("Agg")  # 无显示环境下必须，否则会尝试连 X server
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from common import io  # noqa: E402

VERSION_ORDER = [
    "v1_naive", "v2_coalesced", "v3_smem_tiling", "v4_thread_tiling_1d",
    "v5_thread_tiling_2d", "v6_vectorized", "v7_double_buffer",
    "v8_warp_tiling", "cublas",
]
SHORT = {v: f"V{i + 1}" for i, v in enumerate(VERSION_ORDER[:-1])}
SHORT["cublas"] = "cuBLAS"

TRUSTED_M = 2048          # 唯一被本仓库当作结论的尺寸
PANEL_SIZE = (6.0, 4.5)   # 分图尺寸；总览按同一比例排 2x2，避免拼贴时被拉伸


# --------------------------------------------------------------------------- 读数据
def _numeric(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    """把指定列转成数值，__FILL__ 一律变 NaN（落图时自动断线）。"""
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c].replace(io.FILL, pd.NA), errors="coerce")
    return df


def _load_latest(results: Path, prefix: str) -> Optional[pd.DataFrame]:
    files = sorted(results.glob(f"{prefix}_*.csv"))
    if not files:
        return None
    path = files[-1]
    meta, _ = io.read_csv(path)
    df = pd.read_csv(path, comment="#")
    df.attrs["meta"] = meta
    df.attrs["source"] = path.name
    return _numeric(df, ["N", "speedup", "gbps", "median_ms", "concurrency",
                         "tpot_ms", "ttft_ms", "throughput_tok_s"])


def _load_gemm(results: Path) -> Optional[pd.DataFrame]:
    """合并全部 cuda_gemm_*.csv：同一 (version, M) 由后出现的覆盖。

    不能只读最新一个：每次跑只挑几个版本，最新文件里往往没有 V1，
    画出来就是一条缺头少尾的曲线。
    """
    files = sorted(results.glob("cuda_gemm_*.csv"))
    if not files:
        return None
    frames, meta = [], {}
    for f in files:
        m, _ = io.read_csv(f)
        d = pd.read_csv(f, comment="#")
        meta = m or meta
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["M"] = pd.to_numeric(df["M"], errors="coerce")
    _numeric(df, ["gflops", "ratio_to_cublas"])
    df = df.drop_duplicates(subset=["version", "M"], keep="last")
    df.attrs["meta"] = meta
    df.attrs["source"] = f"{len(files)} cuda_gemm_*.csv (merged)"
    return df


def _load_serve(results: Path) -> Optional[pd.DataFrame]:
    """端到端数据在 results/e2e_base/ 下（按子目录分组），也兼容直接放 results/。"""
    for pattern in ("serve_*.csv", "e2e_base/serve_*.csv", "*/serve_*.csv"):
        files = sorted(results.glob(pattern))
        if files:
            path = files[-1]
            meta, _ = io.read_csv(path)
            df = pd.read_csv(path, comment="#")
            df.attrs["meta"] = meta
            df.attrs["source"] = str(path.relative_to(results))
            return _numeric(df, ["concurrency", "tpot_ms", "throughput_tok_s",
                                 "ttft_ms"])
    return None


def _footer(fig, df: pd.DataFrame) -> None:
    meta = df.attrs.get("meta", {})
    text = (f"{meta.get('gpu', 'unknown')} | torch {meta.get('torch', '?')} | "
            f"cuda {meta.get('cuda', '?')} | seed {meta.get('seed', '?')} | "
            f"src {df.attrs.get('source', '?')}")
    fig.text(0.01, 0.005, text, fontsize=6, color="#666")


def _no_data(ax, msg: str = "no data\n(run the matching bench target)") -> None:
    ax.axis("off")
    ax.text(0.5, 0.5, msg, ha="center", va="center", fontsize=9, color="#999")


def _trusted(df: pd.DataFrame) -> Optional[float]:
    sizes = [m for m in df["M"].dropna().unique()]
    if not sizes:
        return None
    return TRUSTED_M if TRUSTED_M in sizes else max(sizes)


# --------------------------------------------------------------------------- 各面板
def _draw_gemm_bars(ax, df: pd.DataFrame) -> bool:
    """GFLOPS 竖条 + 条上写 relative-to-cuBLAS；只画可信尺寸。"""
    m = _trusted(df)
    if m is None:
        return False
    sub = df[(df["M"] == m) & df["gflops"].notna()].copy()
    sub["order"] = sub["version"].map({v: i for i, v in enumerate(VERSION_ORDER)})
    sub = sub.sort_values("order")
    if sub.empty:
        return False
    labels, vals, ratios = [], [], []
    for _, r in sub.iterrows():
        labels.append(SHORT.get(r["version"], r["version"]))
        vals.append(float(r["gflops"]))
        rt = r.get("ratio_to_cublas")
        ratios.append(f"{rt * 100:.0f}%" if pd.notna(rt) else "")
    colors = ["#1f77b4" if l != "cuBLAS" else "#444" for l in labels]
    bars = ax.bar(range(len(vals)), vals, color=colors, width=0.62)
    for b, v, rt in zip(bars, vals, ratios):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.01, f"{v:.0f}\n{rt}",
                ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=7)
    ax.set_ylabel("GFLOPS")
    ax.set_ylim(0, max(vals) * 1.22)
    ax.grid(alpha=0.25, axis="y")
    ax.set_title(f"SGEMM M=N=K={int(m)}: GFLOPS (2nd line = vs cuBLAS)", fontsize=9)
    return True


def _draw_ops(ax, df: pd.DataFrame) -> bool:
    """speedup 随 N 变化；N=1 是 decode 的真实形状。"""
    fused = df[df["impl"] == "fused"] if "impl" in df.columns else df
    if fused.empty:
        return False
    drew = False
    for op, sub in fused.groupby("op"):
        sub = sub[sub["speedup"].notna()].sort_values("N")
        if sub.empty:
            continue
        ax.plot(sub["N"], sub["speedup"], marker="o", lw=1.6, ms=4, label=str(op))
        drew = True
    if not drew:
        return False
    ax.set_xscale("log", base=2)
    ax.set_xlabel("N (tokens)")
    ax.set_ylabel("speedup vs PyTorch chain")
    ax.axhline(1.0, ls="--", lw=1, color="grey")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, frameon=False)
    ax.set_title("Fused ops: speedup shrinks as batch grows", fontsize=9)
    return True


def _draw_serve(ax_tpot, ax_tput, df: pd.DataFrame) -> bool:
    if df.empty or "concurrency" not in df.columns:
        return False
    # 若新压测脚本同时扫了多个 out_len / input_len，固定取单切片绘图避免混叠
    if "out_len" in df.columns and df["out_len"].nunique(dropna=True) > 1:
        prefer = 128 if (df["out_len"] == 128).any() else df["out_len"].dropna().max()
        df = df[df["out_len"] == prefer]
    if "input_len_target" in df.columns and df["input_len_target"].nunique(dropna=True) > 1:
        df = df[df["input_len_target"] == df["input_len_target"].iloc[0]]
    df = df.sort_values("concurrency")
    c = df["concurrency"].astype(float)
    tp, th = df["tpot_ms"].astype(float), df["throughput_tok_s"].astype(float)

    ax_tpot.plot(c, tp, marker="o", color="#1f77b4")
    ax_tpot.set_ylabel("TPOT (ms/token)")
    ax_tpot.set_title("Serving: TPOT vs concurrency", fontsize=9)
    # 纵轴留一点余量，并把真实的离散度写在角上——否则 7% 的抖动看着像断崖
    if tp.notna().any():
        lo, hi = tp.min(), tp.max()
        pad = max((hi - lo) * 0.35, hi * 0.01)
        ax_tpot.set_ylim(lo - pad, hi + pad)
        ax_tpot.text(0.02, 0.96, f"spread {(hi - lo) / lo * 100:.1f}%",
                     transform=ax_tpot.transAxes, fontsize=7, va="top",
                     color="#666")

    ax_tput.plot(c, th, marker="s", color="#c44")
    ax_tput.set_ylabel("throughput (tok/s)")
    ax_tput.set_title("Serving: throughput vs concurrency", fontsize=9)
    # 吞吐必须 0 基线：这张图要说明的是是否随并发 scale，放大纵轴会把平线画成断崖
    if th.notna().any():
        ax_tput.set_ylim(0, float(th.max()) * 1.25)
        for x, y in zip(c, th):
            if pd.notna(y):
                ax_tput.annotate(f"{y:.1f}", (x, y), textcoords="offset points",
                                 xytext=(0, 6), ha="center", fontsize=6.5,
                                 color="#c44")
        scale = th.max() / max(th.min(), 1e-6)
        if scale >= 1.3:
            tag = f"continuous batching ({scale:.1f}x vs min)"
        else:
            spread = (th.max() - th.min()) / max(th.min(), 1e-6) * 100
            tag = f"all points within {spread:.1f}% -> single-stream server"
        ax_tput.text(0.02, 0.96, tag, transform=ax_tput.transAxes,
                     fontsize=7, va="top", color="#666")
    for ax in (ax_tpot, ax_tput):
        ax.set_xlabel("concurrent clients")
        ax.set_xscale("log", base=2)
        ax.grid(alpha=0.25)
        ax.tick_params(labelsize=7)
    return True


# --------------------------------------------------------------------------- 单图
def plot_gemm(results: Path) -> Optional[Path]:
    df = _load_gemm(results)
    if df is None:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    if not _draw_gemm_bars(axes[0], df):
        plt.close(fig)
        return None
    # 右图：逐版 ratio，带 60% 验收线
    m = _trusted(df)
    sub = df[(df["M"] == m) & df["ratio_to_cublas"].notna()].copy()
    sub["order"] = sub["version"].map({v: i for i, v in enumerate(VERSION_ORDER)})
    sub = sub.sort_values("order")
    axes[1].plot([SHORT.get(v, v) for v in sub["version"]],
                 sub["ratio_to_cublas"], marker="s", color="#2ca02c")
    axes[1].axhline(0.6, ls="--", lw=1, color="grey")
    axes[1].text(0.02, 0.615, "V8 target 60%", fontsize=7, color="grey",
                 transform=axes[1].get_yaxis_transform())
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("ratio to cuBLAS")
    axes[1].set_xlabel("version")
    axes[1].tick_params(axis="x", rotation=30, labelsize=7)
    axes[1].grid(alpha=0.25)
    fig.suptitle("SGEMM: eight-step progression vs cuBLAS", fontsize=10)
    _footer(fig, df)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    out = results / "fig_gemm.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_ops(results: Path) -> Optional[Path]:
    df = _load_latest(results, "ops")
    if df is None:
        return None
    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    if not _draw_ops(ax, df):
        plt.close(fig)
        return None
    _footer(fig, df)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    out = results / "fig_ops.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_serve(results: Path) -> Optional[Path]:
    df = _load_serve(results)
    if df is None:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    if not _draw_serve(axes[0], axes[1], df):
        plt.close(fig)
        return None
    fig.suptitle("Serving layer: TPOT / throughput vs concurrency", fontsize=10)
    _footer(fig, df)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    out = results / "fig_serve.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_overview(results: Path) -> Optional[Path]:
    """2x2 总览：四个面板各自重绘，不拼贴图片（拼贴会因宽高比不同被压扁）。"""
    g = _load_gemm(results)
    o = _load_latest(results, "ops")
    s = _load_serve(results)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))

    ok = False
    if g is not None and _draw_gemm_bars(axes[0][0], g):
        ok = True
    else:
        _no_data(axes[0][0], "no data\n(run make bench-gemm)")
    if o is not None and _draw_ops(axes[0][1], o):
        ok = True
    else:
        _no_data(axes[0][1], "no data\n(run make bench-ops)")
    if s is not None and _draw_serve(axes[1][0], axes[1][1], s):
        ok = True
    else:
        _no_data(axes[1][0], "no data\n(run make e2e)")
        _no_data(axes[1][1], "no data\n(run make e2e)")

    if not ok:
        plt.close(fig)
        return None
    fig.suptitle("llm-decode-kernels: measured on one RTX 4060 Laptop 8GB",
                 fontsize=11)
    if g is not None:
        _footer(fig, g)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    out = results / "fig_overview.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="出图")
    ap.add_argument("--results", default="results")
    args = ap.parse_args(argv)

    results = Path(args.results)
    made = []
    for fn in (plot_gemm, plot_ops, plot_serve):
        p = fn(results)
        if p:
            made.append(p)
            print(f"写出 {p}")
        else:
            print(f"跳过 {fn.__name__}：results/ 里没有对应 CSV")
    ov = plot_overview(results)
    if ov:
        print(f"写出 {ov}")
    else:
        print("跳过 overview：一张图都画不出来")
    if not made:
        print("提示：先跑 make bench-gemm / bench-ops / e2e")
    return 0


if __name__ == "__main__":
    sys.exit(main())
