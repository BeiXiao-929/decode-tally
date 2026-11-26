"""cuda_gemm/benchmark.py —— 八版 SGEMM + cuBLAS 的统一驱动。

文件职责
--------
1. 用 nvcc 把 v1..v8 与 cublas_ref 编到 build/（.gitignore 已忽略），逐个跑
2. 解析每份程序的 `RESULT {json}` 行，按形状汇总成一张宽表
3. 计算 ratio_to_cublas（每个版本相对同形状 cuBLAS 的 GFLOPS 比值）
4. 写 results/cuda_gemm_<timestamp>.csv，头部带环境指纹
5. 控制台直接打印 Markdown 表，便于贴进 README / 报告

为什么用「编译 + 子进程」而不是 torch.utils.cpp_extension
---------------------------------------------------------
V1 到 V8 是渐进版本，需要各自独立的可执行文件，才能在 ncu 下按版本单独采集，
也才能保证每次只测一个 kernel（同进程内多次 launch 会让 ncu 重放变慢且互相污染）。
代价是编译时间，用 --versions 控制范围即可。

用法
----
    python -m cuda_gemm.benchmark --sizes 512,1024,2048
    python -m cuda_gemm.benchmark --versions v1,v3,v8 --sizes 1024 --iters 200
    python -m cuda_gemm.benchmark --dry-run          # 只打印命令，不执行

TODO
----
[ ] 支持 --shapes 文件（多形状批量），当前只支持方形 M=N=K
[ ] 增加 split-K 形状（M=1, N=11008, K=4096 这类 GEMV 退化形态）
[ ] 编译并行化（当前串行 nvcc，8 个版本约 30 秒）

验收标准
--------
- 输出 CSV 含列：version,M,N,K,median_ms,p10_ms,p90_ms,gflops,gbytes,
  error_max,error_cnt,ratio_to_cublas,arch
- 无 nvcc 时打印明确的安装提示并 exit 0（不阻塞 smoke）
- ratio_to_cublas 的分布能复现出文档中 V1 3%–5%、V8 65%–75% 的量级趋势
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from common import io
from common.env import collect, set_seed, DEFAULT_SEED

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
BUILD = REPO / "build"

VERSIONS = [
    "v1_naive",
    "v2_coalesced",
    "v3_smem_tiling",
    "v4_thread_tiling_1d",
    "v5_thread_tiling_2d",
    "v6_vectorized",
    "v7_double_buffer",
    "v8_warp_tiling",
]
CUBLAS = "cublas"


def detect_arch() -> str:
    """优先按真实设备算力选 arch；无卡时退回 sm_89（4090 同代，便于离线编译检查）。"""
    try:
        import torch

        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(0)
            return f"sm_{major}{minor}"
    except Exception:
        pass
    return "sm_89"


def detect_peak_gflops(clk_mhz: Optional[float], allow: bool = False) -> Optional[float]:
    """FP32 理论峰值 = SM 数 × 128 (每 SM 每 cycle 的 FP32 lane) × 2 (FMA) × 最高时钟。

    分母必须用**最高**时钟（clocks.max.sm），不能用当前时钟：后者随负载/降频在
    1890–2600 之间漂移，会让同一份代码的 %peak 差 37%。

    为什么要有这一列：ratio_to_cublas 的分母本身会随尺寸抖动（同一张卡上
    cuBLAS 在 1024 能跑到 74% 峰值、在 2048 掉到 46%），比值跟着一起抖，
    拿它当主指标会被追问得很被动。pct_peak 是绝对坐标，跨尺寸可比。
    """
    if not allow or not clk_mhz:
        return None
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        sm = torch.cuda.get_device_properties(0).multi_processor_count
        return sm * 128 * 2 * clk_mhz / 1e3  # MHz → GFLOPS
    except Exception:
        return None


def compile_one(src: Path, exe: Path, arch: str, dry: bool) -> bool:
    cmd = [
        "nvcc", "-O3", "-std=c++17", f"-arch={arch}", "-lineinfo",
        "-Xptxas", "-v",  # 打印寄存器/SMEM 用量：V5 的 occupancy 分析要用
        str(src), "-o", str(exe),
    ]
    if "cublas" in src.name:
        cmd += ["-lcublas"]
    if dry:
        print("  " + " ".join(cmd))
        return True
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"[FAIL] 编译 {src.name}\n{proc.stdout}\n{proc.stderr}", file=sys.stderr)
        return False
    # -Xptxas -v 的寄存器用量打到 stderr，这里抽出来存档，便于报告里引用
    for line in proc.stderr.splitlines():
        if "registers" in line or "smem" in line or "spill" in line:
            print(f"    {src.name}: {line.strip()}")
    return True


def run_one(exe: Path, m: int, n: int, k: int, warmup: int, iters: int,
            check: bool, warmup_ms: float = 1000.0) -> Optional[Dict[str, Any]]:
    cmd = [str(exe), str(m), str(n), str(k), "--warmup", str(warmup),
           "--warmup-ms", f"{warmup_ms:g}", "--iters", str(iters)]
    if not check:
        cmd.append("--no-check")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode not in (0, 4):  # 4 = 数值超差不致命，仍要记录
        print(f"[FAIL] 运行 {exe.name}: rc={proc.returncode}\n{proc.stderr}",
              file=sys.stderr)
        return None
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT "):
            try:
                return json.loads(line[len("RESULT "):])
            except json.JSONDecodeError:
                continue
    print(f"[FAIL] {exe.name} 未输出 RESULT 行", file=sys.stderr)
    return None


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="SGEMM 八版 + cuBLAS 对比")
    ap.add_argument("--sizes", default="512,1024,2048",
                    help="逗号分隔的方形边长，例如 512,1024")
    ap.add_argument("--versions", default="all",
                    help="all 或逗号分隔的版本前缀，例如 v1,v3,v8")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--warmup-ms", type=float, default=1000.0,
                    help="墙钟预热下限（毫秒）。固定次数预热会让小尺寸在低频下被测，"
                         "512³ 因此被低估约 30%%；默认 1000 ms")
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--arch", default=None)
    ap.add_argument("--out", default=str(REPO / "results"))
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--skip-cublas", action="store_true")
    ap.add_argument("--peak-gflops", type=float, default=None,
                    help="FP32 理论峰值（如 13824）。不传则该列写 __FILL__："
                         "WSL 下时钟读数不可靠，不猜")
    ap.add_argument("--peak-auto", action="store_true",
                    help="用 nvidia-smi 的 clocks.max.sm 自动估算峰值（仅限可锁频的机器，"
                         "WSL 下会给出 3105 MHz 之类的假值）")
    ap.add_argument("--repeats", type=int, default=1,
                    help="同一 (版本, 尺寸) 重复跑几次，取最快一轮并报告轮间离散度。"
                         "未锁频的机器上强烈建议 3：单轮数字的轮间波动可达 30%%")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    set_seed(args.seed)

    if shutil.which("nvcc") is None:
        print("[SKIP] 未找到 nvcc。cuda_gemm 需要 CUDA Toolkit（nvcc），"
              "安装后重试：apt install cuda-toolkit-12-1 或使用 NVIDIA 官方镜像。\n"
              "        其余模块（triton_ops / vllm_integration）不依赖 nvcc。")
        return 0

    if args.versions == "all":
        wanted = VERSIONS
    else:
        prefixes = [v.strip() for v in args.versions.split(",") if v.strip()]
        wanted = [v for v in VERSIONS if any(v.startswith(p) for p in prefixes)]
        if not wanted:
            print(f"[FAIL] --versions 未匹配到任何版本：{args.versions}", file=sys.stderr)
            return 2

    arch = args.arch or detect_arch()
    sizes = [int(s) for s in args.sizes.split(",") if s.strip()]
    BUILD.mkdir(parents=True, exist_ok=True)

    # 时钟只用于换算峰值，不影响测量；collect() 内部查一次 nvidia-smi
    env_info = collect(seed=args.seed)
    # 峰值分母只在显式给出时才算：WSL 下 nvidia-smi 的 clocks.sm / clocks.max.sm
    # 三次分别读到 1890 / 2600 / 3105 MHz（峰值 11612 / 15974 / 19077，差 64%），
    # 用它当分母会让同一份代码的 %peak 在 4.5%–7.7% 之间乱跳。
    # 纪律：分母不可信 → 这一列写 __FILL__，不猜。
    peak_gflops = args.peak_gflops
    if peak_gflops is None and args.peak_auto:
        peak_gflops = detect_peak_gflops(
            env_info.get("clock_max_sm_mhz") or env_info.get("clock_sm_mhz"),
            allow=True)

    print(f"arch={arch} sizes={sizes} "
          f"versions={wanted + ([] if args.skip_cublas else [CUBLAS])} "
          f"check={'off' if args.no_check else 'on(full<=2e8, 超出采样32行)'}")
    if peak_gflops:
        print(f"FP32 理论峰值 = {peak_gflops:.0f} GFLOPS（显式给定；pct_peak 以此为分母）")
    else:
        print("pct_peak 留 __FILL__：本机拿不到可信时钟（WSL 下 clocks.* 读数不可靠）。"
              "需要该列请用 --peak-gflops 显式给分母。")
    built: Dict[str, Path] = {}
    for name in wanted + ([] if args.skip_cublas else [CUBLAS]):
        src = ROOT / (f"{name}.cu" if name != CUBLAS else "cublas_ref.cu")
        if not src.exists():
            print(f"[WARN] 缺少源文件 {src}", file=sys.stderr)
            continue
        exe = BUILD / (name + (".exe" if os.name == "nt" else ""))
        print(f"[build] {src.name}")
        if compile_one(src, exe, arch, args.dry_run):
            built[name] = exe
    if not built:
        print("[FAIL] 没有任何可执行文件编译成功", file=sys.stderr)
        return 1

    rows: List[Dict[str, Any]] = []
    total = len(sizes) * len(built)
    done = 0
    for m in sizes:
        per_size: Dict[str, Dict[str, Any]] = {}
        for name, exe in built.items():
            # 子进程是 capture_output 的，不打这行的话整轮跑完前屏幕全黑，
            # 用户无法区分「在算」和「卡死」——大尺寸下这个差别是分钟级的。
            done += 1
            est = 2.0 * m ** 3 / 1e9  # 单次 FLOPs（十亿），用于粗略估时
            print(f"  [{done}/{total}] M=N=K={m} {name} 跑 "
                  f"({args.warmup}+{args.warmup_ms:.0f}ms 预热 / {args.iters} 次计时，"
                  f"单次约 {est:.0f} GFLOP) ...", end="", flush=True)
            # 未锁频机器上「同一配置、不同轮次」的差异可以到 30%：
            # 笔记本 GPU 的 boost 时钟取决于前面的负载历史（冷启动爬坡 + 热降频）。
            # 所以重复 N 轮、报最快一轮，并把轮间离散度一起写进 CSV —— 否则
            # 版本间的 20% 提升可能只是「这次排得靠前」。
            medians: List[float] = []
            best: Optional[Dict[str, Any]] = None
            for _ in range(max(1, args.repeats)):
                res = run_one(exe, m, m, m, args.warmup, args.iters,
                              not args.no_check, args.warmup_ms)
                if not res:
                    break
                medians.append(res["median_ms"])
                if best is None or res["median_ms"] < best["median_ms"]:
                    best = res
            if best:
                spread = (100.0 * (max(medians) - min(medians)) / min(medians)
                          if len(medians) > 1 else 0.0)
                best["_repeats"] = len(medians)
                best["_spread_pct"] = spread
                per_size[name] = best
                extra = (f"（{len(medians)} 轮，轮间差 {spread:.1f}%）"
                         if len(medians) > 1 else "")
                print(f" {best['median_ms']:.4f} ms / {best['gflops']:.1f} GFLOPS{extra}",
                      flush=True)
            else:
                print(" FAILED", flush=True)
        base = per_size.get(CUBLAS, {}).get("gflops")
        for name, res in per_size.items():
            ratio = (res["gflops"] / base) if base else None
            rows.append({
                "version": name,
                "M": res["M"], "N": res["N"], "K": res["K"],
                "median_ms": round(res["median_ms"], 4),
                "p10_ms": round(res["p10_ms"], 4),
                "p90_ms": round(res["p90_ms"], 4),
                "gflops": round(res["gflops"], 2),
                "pct_peak": (round(100.0 * res["gflops"] / peak_gflops, 2)
                             if peak_gflops else io.FILL),
                "gbytes": round(res["gbytes"], 2),
                # 负数表示 harness 跳过了对拍，写 __FILL__ 而不是 -1
                "error_max": (res["error_max"] if res["error_max"] >= 0 else io.FILL),
                "error_cnt": (res["error_cnt"] if res["error_cnt"] >= 0 else io.FILL),
                "check_mode": res.get("check_mode", io.FILL),
                "ratio_to_cublas": round(ratio, 4) if ratio else io.FILL,
                "repeats": res.get("_repeats", 1),
                "run_spread_pct": round(res.get("_spread_pct", 0.0), 2),
                "arch": arch,
            })

    env = collect(seed=args.seed,
                  extra={"module": "cuda_gemm.benchmark", "arch": arch,
                         "peak_gflops": round(peak_gflops, 1) if peak_gflops else None})
    out = io.write_csv(io.result_path("cuda_gemm", args.out), rows, env,
                       extra_meta={"warmup": args.warmup,
                                   "warmup_ms": args.warmup_ms,
                                   "iters": args.iters,
                                   "repeats": args.repeats})
    print(f"\n写出 {out}")

    # 控制台表格：直接可贴进报告
    print(f"\n| version | M | median_ms | GFLOPS | %peak | ratio_to_cublas "
          f"| err_max | check | spread |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['version']} | {r['M']} | {r['median_ms']} | {r['gflops']} "
              f"| {r['pct_peak']} | {r['ratio_to_cublas']} | {r['error_max']} "
              f"| {r['check_mode']} | {r['run_spread_pct']}% |")
    print("\n注意：ratio_to_cublas 只有在锁频 + 同 arch + 同 cublasSgemm 口径下才可比，"
          "跨机器比较无意义；分母本身随尺寸抖动时，优先看 %peak。"
          "\n      spread 是同一配置重复跑的轮间离散度；它大于版本间差异时，"
          "那一版「更快」不能算结论。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
