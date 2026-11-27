"""tools/fill_tables.py —— 把 results/*.csv 的真实数据回填进 README 的自动区块。

设计约束（为什么这么做）
------------------------
1. **只改标记之间**：README 里用 `<!-- AUTO:name -->` … `<!-- /AUTO:name -->` 圈出
   表格，脚本只替换这段，正文判读、脚注、其他 __FILL__ 一律不碰。
   这样"自动填充"不会把人工写的分析覆盖掉，也不会误改别的表格。
2. **没有数据就不动**：某张表需要的数据不在 CSV 里时，保持原样并写进报告，
   绝不生成占位数字。这是 __FILL__ 纪律的延续。
3. **可 dry-run**：`--dry-run` 只打印将要写入的内容，不落盘。

用法
----
    python -m tools.fill_tables --dry-run      # 预览
    python -m tools.fill_tables                # 写入 README
    python -m tools.fill_tables --dump-columns # 打印 CSV 列名（排查键名不匹配）

验收标准
--------
- 对同一份 CSV 连跑两次，README 内容不变（幂等）
- CSV 缺失时退出码 0，README 不被修改，报告里写明缺什么
- 生成的表格列数与 README 原有表头一致
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from common.io import FILL, read_csv  # noqa: E402

README = REPO / "README.md"
TOC_README = REPO / "triton_ops" / "README.md"
AUTO_RE = r"(<!-- AUTO:{name} -->)(.*?)(<!-- /AUTO:{name} -->)"

OPS = [("rmsnorm", "add_rmsnorm"), ("rope", "rope"),
       ("swiglu18944", "swiglu (ffn=18944)")]
# 明细表还要包含 ffn=11008 这一档（L2 用 Llama 的形状），否则填一次会把这些行弄丢
DETAIL_OPS = [("rmsnorm", "rmsnorm"), ("rope", "rope"),
              ("swiglu11008", "swiglu 11008"),
              ("swiglu18944", "swiglu 18944")]


def latest(pattern: str) -> Optional[Path]:
    files = sorted((REPO / "results").glob(pattern))
    return files[-1] if files else None


def fnum(x: Optional[str], nd: int = 2) -> str:
    """数值格式化；非数值（含 __FILL__）原样返回，不猜。"""
    if x in (None, "", FILL):
        return FILL
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


def pick(row: Dict[str, str], *keys: str) -> Optional[str]:
    for k in keys:
        if k in row and row[k] not in ("", None):
            return row[k]
    return None


def load_ops() -> Dict[tuple, Dict[str, Dict[str, str]]]:
    p = latest("ops_*.csv")
    if not p:
        return {}
    _, rows = read_csv(p)
    out: Dict[tuple, Dict[str, Dict[str, str]]] = {}
    for r in rows:
        op = pick(r, "op")
        n = pick(r, "N")
        impl = pick(r, "impl")
        if not op or n is None or not impl:
            continue
        out.setdefault((op, int(float(n))), {})[impl] = r
    return out


def build_ops_table(ops, n: int, with_kernel: bool) -> Optional[str]:
    lc = load_launch_counts() if with_kernel else {}
    got = {op: ops.get((op, n)) for op, _ in OPS}
    if not any(got.values()):
        return None
    head = ("| 算子 | PyTorch 串联 ms | 融合 ms | 加速比 | 有效带宽 前→后 GB/s |"
            + (" kernel 数 |" if with_kernel else ""))
    sep = "|---|---|---|---|---|" + ("---|" if with_kernel else "")
    lines = [head, sep]
    for op, label in OPS:
        pair = got.get(op) or {}
        b, f = pair.get("baseline"), pair.get("fused")
        if not b or not f:
            lines.append(f"| {label} | {FILL} | {FILL} | {FILL} | {FILL} → {FILL} |"
                         + (f" {FILL} |" if with_kernel else ""))
            continue
        sp = pick(f, "speedup")
        sp_txt = f"{float(sp):.2f}×" if sp not in (None, FILL) else FILL
        row = (f"| {label} | {fnum(pick(b, 'median_ms'), 5)} | "
               f"{fnum(pick(f, 'median_ms'), 5)} | {sp_txt} | "
               f"{fnum(pick(b, 'gbps'), 1)} → {fnum(pick(f, 'gbps'), 1)} |")
        if with_kernel:
            pair_lc = lc.get(op) or lc.get(op.rstrip("0123456789")) or {}
            kb, kf = pair_lc.get("baseline"), pair_lc.get("fused")
            row += (f" {kb} → {kf} |" if kb and kf else f" {FILL} |")
        lines.append(row)
    return "\n".join(lines)


def build_ops_detail(ops) -> Optional[str]:
    if not ops:
        return None
    ns = sorted({n for (_, n) in ops})
    head = ("| 算子 | N | baseline ms | fused ms | speedup | baseline GB/s | "
            "fused GB/s | kernel 数（前 → 后） |")
    lines = [head, "|---|---|---|---|---|---|---|---|"]
    launch = load_launch_counts()      # 一次读盘，别在双层循环里反复读
    for op, label in DETAIL_OPS:
        for n in ns:
            pair = ops.get((op, n)) or {}
            b, f = pair.get("baseline"), pair.get("fused")
            if not b or not f:
                continue
            sp = pick(f, "speedup")
            sp_txt = f"{float(sp):.2f}" if sp not in (None, FILL) else FILL
            pair_lc = launch.get(op) or launch.get(op.rstrip("0123456789")) or {}
            kb = pair_lc.get("baseline") or FILL
            kf = pair_lc.get("fused") or FILL
            k_txt = f"{kb} → {kf}" if kb != FILL and kf != FILL else FILL
            lines.append(
                f"| {label} | {n} | {fnum(pick(b,'median_ms'),5)} | "
                f"{fnum(pick(f,'median_ms'),5)} | {sp_txt} | "
                f"{fnum(pick(b,'gbps'),1)} | {fnum(pick(f,'gbps'),1)} | {k_txt} |")
    return "\n".join(lines) if len(lines) > 2 else None


def build_gemm() -> Optional[str]:
    # 不能只读最新一个 CSV：每次跑往往只挑几个版本（例如 --versions v3,v5），
    # 最新文件里没有 v1，只读它会把 V1 误判成"骨架"。改为扫描全部 CSV，
    # 同一 (version, M) 由后出现的覆盖——文件名带时间戳，sorted 后即时间序。
    files = sorted((REPO / "results").glob("cuda_gemm_*.csv"))
    if not files:
        return None
    by = {}
    src = {}          # 记录每个 (version, M) 来自哪个文件，供脚注说明
    for f in files:
        _, rows = read_csv(f)
        for r in rows:
            v = pick(r, "version")
            m = pick(r, "M")
            if v and m:
                by[(v, int(float(m)))] = r
                src[(v, int(float(m)))] = f.name
    if not by:
        return None
    # 优先用 2048³：小尺寸受 launch 开销、block 数不足（512³ 只有 16 个 block，
    # 而卡上有 24 个 SM）影响，不代表稳态性能；1024³ 的个别行 spread 可达 36%。
    # 2048³ 是三者中最稳、也最能代表"做得有多好"的尺寸。
    sizes = {k[1] for k in by}
    want_m = 2048 if 2048 in sizes else max(sizes)
    label = {"v1_naive": "V1", "v2_coalesced": "V2", "v3_smem_tiling": "V3",
             "v4_thread_tiling_1d": "V4", "v5_thread_tiling_2d": "V5",
             "v6_vectorized": "V6", "v7_double_buffer": "V7",
             "v8_warp_tiling": "V8", "cublas": "cuBLAS"}
    desc = {"v1_naive": "每线程 1 元素", "cublas": "对照组",
            "v2_coalesced": "warp 内合并访存",
            "v3_smem_tiling": "SMEM block tiling",
            "v4_thread_tiling_1d": "每线程 4 元素",
            "v5_thread_tiling_2d": "每线程 8×8",
            "v6_vectorized": "float4 向量化",
            "v7_double_buffer": "双缓冲 + 16B cp.async",
            "v8_warp_tiling": "warp tiling + padding"}
    # 每元素 load 次数是**代码结构**决定的，不是测出来的，所以写死在脚本里而非 CSV 里。
    # 放在同一张表里，是为了让"改动 → 访存量 → 加速比"三列并排，读者不用来回翻。
    load = {"v1_naive": "**2K** / 0",
            "v2_coalesced": "2K / 0",
            "v3_smem_tiling": "**2K/32** / 2K",
            "v4_thread_tiling_1d": "2K/32 / 2K/4",
            "v5_thread_tiling_2d": "2K/32 / **2K/8**",
            "v6_vectorized": "同上",
            "v7_double_buffer": "同上",
            "v8_warp_tiling": "同上",
            "cublas": "—"}
    head = ("| 版本 | 核心改动 | 每元素 load（全局 / SMEM） | "
            f"GFLOPS@{want_m} | 倍数 | 达 cuBLAS |")
    lines = [head, "|---|---|---|---|---|---|"]
    order = ["v1_naive", "v2_coalesced", "v3_smem_tiling", "v4_thread_tiling_1d",
             "v5_thread_tiling_2d", "v6_vectorized", "v7_double_buffer",
             "v8_warp_tiling"]
    prev: Optional[float] = None      # 链上前一个"有数"版本的 GFLOPS，用于算倍数
    prev_src: Optional[str] = None    # 它的数据来自哪个 CSV，用来判断倍数是否跨轮
    dens: Dict[int, List[str]] = {}   # 反推出的"那一轮 cuBLAS 分母" → 命中它的版本
    for v in order:
        r = by.get((v, want_m))
        if not r:
            # 未实现的版本写 N/A（骨架），不写 __FILL__：
            # 前者说明"这版还没写"，后者会被误读成"写了没测"。
            lines.append(f"| {label[v]} | {desc[v]} | {load[v]} | N/A（骨架） | — | — |")
            continue
        g = pick(r, "gflops")
        try:
            gv: Optional[float] = float(g) if g not in (None, FILL) else None
        except (TypeError, ValueError):
            gv = None
        if v == "v1_naive":
            mult = "1.00×（基准）"
        elif gv is not None and prev:
            ratio_prev = gv / prev
            mult = f"{ratio_prev:.2f}×"
            # 分子分母来自不同 CSV 时必须打 ※：跨轮噪声可达 15%，这个倍数只能当量级看
            if src[(v, want_m)] != prev_src:
                mult += " ※"
            # 小于 1 的一律打 ⚠️：这是"负结果"，不能被读成优化
            if ratio_prev < 1.0:
                mult += " ⚠️"
        else:
            mult = FILL
        ratio = pick(r, "ratio_to_cublas")
        ratio_txt = (f"{float(ratio)*100:.1f}%" if ratio not in (None, FILL) else FILL)
        # 用 gflops ÷ ratio 反推"这一行当时用的 cuBLAS 分母"。若各版本分母不同，
        # 说明「达 cuBLAS」列是各轮各自算的——读者按本表行间相除会复现不出来，
        # 必须在脚注里点明（这是最容易被当成 bug 的地方）。
        try:
            if gv and ratio not in (None, FILL) and float(ratio) > 0:
                key = int(round(gv / float(ratio), -2))
                dens.setdefault(key, []).append(label[v])
        except (TypeError, ValueError, ZeroDivisionError):
            pass
        lines.append(f"| {label[v]} | {desc[v]} | {load[v]} | "
                     f"{fnum(g, 1)} | {mult} | {ratio_txt} |")
        if gv is not None:
            prev, prev_src = gv, src[(v, want_m)]
    # cuBLAS 单独一行：它不参与"渐进链"，倍数对它没有意义
    r = by.get(("cublas", want_m))
    ratio = pick(r, "ratio_to_cublas") if r else None
    lines.append("| cuBLAS | 对照组 | — | "
                 + (fnum(pick(r, "gflops"), 1) if r else "N/A")
                 + " | — | 100% |")
    if r:
        try:
            cg = float(pick(r, "gflops"))
            dens.setdefault(int(round(cg, -2)), []).append("cuBLAS")
        except (TypeError, ValueError):
            pass
    lines.append("")
    # 只输出"数据出处"一行，判断与解释留在 README 的人工脚注里——
    # 脚本生成解释会与人工文字重复，两处都需要维护。
    order = order + ["cublas"]
    used = sorted({src[(v, want_m)] for v in order if (v, want_m) in by})
    mult_note = ("> 倍数 = 相对链上**前一个已实测版本**（V1 为基准）；`※` = 分子分母来自不同 CSV，"
                 "只能当量级看；`N/A（骨架）` = 这一版还没实现，不是没跑。")
    if len(dens) > 1:
        # 「达 cuBLAS」的分母逐轮不同：不写清楚，读者一除就以为算错了。
        groups = "、".join(f"{'/'.join(labels)} ≈{d}"
                           for d, labels in sorted(dens.items(), key=lambda kv: kv[1][0]))
        mult_note += ("\n> **「达 cuBLAS」用的是各版自己那一轮的 cuBLAS**（"
                      + groups + "），末行 cuBLAS 是最近一次测量；"
                      "所以本表不能靠行间相除复现百分比——同轮可比的只有 `倍数` 列。")
    if len(used) <= 1:
        foot = (mult_note + "\n> "
                f"数据来自 `results/{used[0] if used else '?'}`（M=N=K={want_m}，同轮）。")
    else:
        # 分次跑不同版本很常见，此时每个数来自各自最近一轮——必须提示，
        # 否则读者会拿 A 轮的 V1 与 B 轮的 V5 直接相比（跨轮可差 15%）。
        foot = (mult_note + "\n> "
                f"数据来自 {len(used)} 个文件（各版本最近一次测量）："
                + "、".join(f"`{u}`" for u in used)
                + f"（M=N=K={want_m}）。**跨文件比较会有 15% 量级的偏差，"
                "同轮比值请以 cuda_gemm/README.md 为准。**")
    lines.append(foot)
    return "\n".join(lines)


def load_launch_counts() -> Dict[str, Dict[str, str]]:
    """读 results/launch_counts.csv（nsys cuda_api_sum 的 cudaLaunchKernel + cuLaunchKernel ÷ 调用次数）。

    为什么要这个文件：WSL2 的 CUPTI 不上报 kernel 活动，`torch.profiler` 与 nsys 的
    kernel 报告都拿不到数；但 API 活动是通的，所以"每次调用发了几次 launch"可以测。
    注意 CUDA 有两套发射 API：torch 走 cudaLaunchKernel（Runtime），Triton 走
    cuLaunchKernel（Driver），只数一个会漏掉另一半。
    """
    f = REPO / "results" / "launch_counts.csv"
    if not f.exists():
        return {}
    _, rows = read_csv(f)
    return {pick(r, "op") or "": {"baseline": pick(r, "baseline") or "",
                                  "fused": pick(r, "fused") or ""} for r in rows}


def load_serve(sub: str) -> Dict[int, Dict[str, str]]:
    """读 results/<sub>/serve_*.csv，按并发档位索引。"""
    d = REPO / "results" / sub
    files = sorted(d.glob("serve_*.csv")) if d.exists() else []
    if not files:
        return {}
    _, rows = read_csv(files[-1])
    out: Dict[int, Dict[str, str]] = {}
    for r in rows:
        c = pick(r, "concurrency")
        if c not in (None, FILL):
            out[int(float(c))] = r
    return out


def build_e2e() -> Optional[str]:
    """生成端到端表：按并发客户端列出 TPOT / TTFT / 吞吐。

    列为什么不是「基线 / 优化后 / 降幅」：A/B 需要把 patch 注入加载模型的进程，
    本机服务在 WSL 之外无法注入（见 README 说明）。与其留两列 N/A，不如把能测的
    都放出来——TPOT 与吞吐本身就是可解释的结论。
    """
    base = load_serve("e2e_base")
    if not base:
        return None
    lines = ["| 并发客户端 | TPOT ms | TTFT ms | 总吞吐 tok/s | 说明 |",
             "|---|---|---|---|---|"]
    tputs = []
    rows = []
    for c in sorted(base):
        r = base[c]
        tpot = pick(r, "tpot_ms")
        ttft = pick(r, "ttft_ms")
        tput = pick(r, "throughput_tok_s")
        if tpot in (None, FILL):
            continue
        tputs.append(float(tput) if tput not in (None, FILL) else None)
        rows.append((c, tpot, ttft, tput))
    for idx, (c, tpot, ttft, tput) in enumerate(rows):
        base_tput = tputs[0] if tputs and tputs[0] else None
        if idx == 0:
            note = "单请求基线"
        elif base_tput and tputs[idx] and tputs[idx] >= 1.3 * base_tput:
            note = f"连续批处理（{tputs[idx] / base_tput:.2f}×）"
        else:
            note = "TTFT 为排队时间"
        lines.append(f"| {c} | {fnum(tpot, 2)} | {fnum(ttft, 1)} | {fnum(tput, 2)} | {note} |")
    # 判断服务端是否真的并发：吞吐不随并发增长即为串行
    valid = [t for t in tputs if t]
    if len(valid) >= 2 and max(valid) < 1.3 * min(valid):
        lines.append("")
        lines.append("> ⚠️ **并发不 scale**：总吞吐在各并发档位几乎相同"
                     f"（{min(valid):.1f}–{max(valid):.1f} tok/s），说明服务端是**单流串行**"
                     "（`max_num_seqs≈1`，无 continuous batching）。因此本表的并发行测的是"
                     "**排队时间**，不是批处理；TPOT 才是有效数据。")
    elif len(valid) >= 2:
        lines.append("")
        lines.append(f"> ✅ **Continuous Batching 生效**：总吞吐从 {min(valid):.1f} 扩展到 "
                     f"{max(valid):.1f} tok/s（**{max(valid) / min(valid):.2f}×**）。")
    return "\n".join(lines)


def build_synth() -> Optional[str]:
    """合成 decode 负载的端到端换算表（不含 lm_head / 单请求 / eager 模式）。"""
    p = latest("synth/synth_*.csv")
    if not p:
        return None
    _, rows = read_csv(p)
    by = {pick(r, "impl"): r for r in rows}
    b, f = by.get("baseline"), by.get("fused")
    if not b or not f:
        return None
    lines = ["| 实现 | ms/token | tok/s | 有效带宽 GB/s | 占峰值 | 加速比 |",
             "|---|---|---|---|---|---|"]
    lines.append(f"| PyTorch 串联 | {fnum(pick(b,'median_ms'), 2)} | "
                 f"{fnum(pick(b,'tok_s'), 1)} | {fnum(pick(b,'eff_gbps'), 1)} | "
                 f"{100*float(pick(b,'eff_gbps'))/272:.0f}% | 1.00× |")
    lines.append(f"| 三算子融合 | {fnum(pick(f,'median_ms'), 2)} | "
                 f"{fnum(pick(f,'tok_s'), 1)} | {fnum(pick(f,'eff_gbps'), 1)} | "
                 f"{100*float(pick(f,'eff_gbps'))/272:.0f}% | "
                 f"{fnum(pick(f,'speedup'), 2)}× |")
    bm, fm = float(pick(b, "median_ms")), float(pick(f, "median_ms"))
    layers = pick(f, "layers") or "?"
    lines.append("")
    lines.append(f"> 每 token 省 **{bm - fm:.2f} ms**，端到端降幅 **{100*(1-fm/bm):.1f}%**"
                 f"（{layers} 层合成模型，1.08B 随机权重，fp16 ≈ 2.16 GB，"
                 f"kv_len {pick(f,'kv_len')}，单请求，**eager 模式**）。")
    lines.append("> **这个降幅不能当端到端收益宣称**：每层省 "
                 f"{(bm - fm) * 1000 / float(layers):.0f} µs，而三个算子在 B=1 实测只省约 50 µs/层，"
                 "差额来自 baseline 每层多发的 ~19 个 Python op 调度开销。"
                 "vLLM 用 CUDA Graph 已经把这块吃掉了（实测 TPOT 135 GB/s，介于本表两行之间），"
                 "所以真实系统的剩余空间是**字节数**，量级 5%–15%。")
    # 带宽数字必须从 CSV 算，不能写死：上一版把旧的 100 → 158 硬编码在这里，
    # 于是每次重新回填都会用旧轮次的数字覆盖掉本表刚算出的新值。
    lines.append("> 可迁移的结论是**带宽效率**：同一份 decode 逻辑，换算子后 "
                 f"{float(pick(b, 'eff_gbps')):.0f} → {float(pick(f, 'eff_gbps')):.0f} GB/s。")
    return "\n".join(lines)


def apply_block(text: str, name: str, table: Optional[str],
                report: List[str]) -> str:
    pat = re.compile(AUTO_RE.format(name=re.escape(name)), re.S)
    m = pat.search(text)
    if not m:
        report.append(f"- `{name}`：README 里没有对应标记，跳过")
        return text
    # 嵌套检查：若本区块内还含其他开标记，说明标记插错位了。
    # 不加这道检查的后果很具体——替换本块会把内层标记一起吞掉，
    # 之后内层报"没有标记"，但数据其实没填，属于最难查的一类静默失败。
    if "<!-- AUTO:" in m.group(2):
        report.append(f"- `{name}`：区块内嵌套了其他 AUTO 标记，标记位置有误，跳过（未改动）")
        return text
    if table is None:
        report.append(f"- `{name}`：缺数据（CSV 不存在或无匹配行），保持原样")
        return text
    return pat.sub(lambda mm: f"{mm.group(1)}\n{table}\n{mm.group(3)}", text)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--dump-columns", action="store_true")
    args = ap.parse_args(argv)

    ops = load_ops()
    if args.dump_columns:
        p = latest("ops_*.csv")
        if p:
            _, rows = read_csv(p)
            print(f"{p.name} 列名：", list(rows[0]) if rows else "空表")
        p = latest("cuda_gemm_*.csv")
        if p:
            _, rows = read_csv(p)
            print(f"{p.name} 列名：", list(rows[0]) if rows else "空表")
        return 0

    report: List[str] = []
    plans = [
        (README, "ops-b1", build_ops_table(ops, 1, with_kernel=True)),
        (README, "ops-b128", build_ops_table(ops, 128, with_kernel=False)),
        (README, "gemm", build_gemm()),
        (TOC_README, "ops-detail", build_ops_detail(ops)),
        (README, "e2e", build_e2e()),
        (README, "synth", build_synth()),
    ]

    for path, name, table in plans:
        if not path.exists():
            report.append(f"- `{name}`：{path.name} 不存在，跳过")
            continue
        text = path.read_text(encoding="utf-8")
        new = apply_block(text, name, table, report)
        if args.dry_run:
            if table:
                print(f"\n=== {path.name} :: {name} ===")
                print(table)
        elif new != text:
            path.write_bytes(new.encode("utf-8"))
            report.append(f"- `{name}`：已写入 {path.name}")

    out = REPO / "results" / "FILL_REPORT.md"
    body = ["# 回填报告", "",
            "由 `python -m tools.fill_tables` 生成。只替换 `AUTO` 标记之间的内容。", ""]
    body += report or ["- 没有可回填的区块"]
    body += ["", "## 仍然缺的（三类，每一类都能指到一条原因）", "",
             "| 类别 | 典型项 | 为什么自动化填不上 |",
             "|---|---|---|",
             "| A 尚未实现 | V2 / V4 / V8 的 GFLOPS | 源码仍是 `SKELETON`，跑出来的数不是这一版的证据 |",
             "| B 环境受限 | ncu 计数器、nsys kernel 时间线、多卡通信、7B 端到端 | WSL2 不向 CUPTI 暴露计数器（`ERR_NVGPUCTRPERM` / `SKIPPED`）；8 GB 显存装不下 7B |",
             "| C 需外部服务 | vLLM 端到端 A/B 的 TPOT 降幅 | patch 必须注入**加载模型的那个进程**，服务在 WSL 之外 |"]
    if not args.dry_run:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(("\n".join(body) + "\n").encode("utf-8"))
        print(f"报告：{out}")
    print("\n".join(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())