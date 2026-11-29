"""环境指纹。峰值算力用 clocks.max.sm 的常数，别用实测 clocks.sm。"""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import shutil
import subprocess
import sys
from datetime import datetime
from typing import Any, Dict, Optional

DEFAULT_SEED = 1234

# 结果文件头部固定键序：新增键必须追加在末尾，禁止重排（历史 CSV 才能纵向合并）
HEADER_KEYS = [
    "gpu", "gpu_mem_gb", "driver", "cuda", "torch", "triton", "vllm",
    "clock_sm_mhz", "clock_mem_mhz", "clock_max_sm_mhz", "seed",
]


# --------------------------------------------------------------------------- #
# 底层：安全调用外部命令
# --------------------------------------------------------------------------- #
def _run(cmd: list[str], timeout: int = 15) -> Optional[str]:
    """执行命令并返回 stdout；命令不存在/超时/非零退出统一返回 None。"""
    if shutil.which(cmd[0]) is None:
        return None
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, check=False
        )
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


def _pkg_version(name: str) -> Optional[str]:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# 采集
# --------------------------------------------------------------------------- #
def gpu_info() -> Dict[str, Any]:
    """返回 {gpu, gpu_mem_gb, driver}；优先 nvidia-smi，其次 torch。"""
    info: Dict[str, Any] = {"gpu": None, "gpu_mem_gb": None, "driver": None}
    raw = _run([
        "nvidia-smi",
        "--query-gpu=name,memory.total,driver_version",
        "--format=csv,noheader,nounits",
    ])
    if raw:
        first = raw.splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        if len(parts) >= 3:
            try:
                info["gpu_mem_gb"] = round(float(parts[1]) / 1024.0, 1)
            except ValueError:
                info["gpu_mem_gb"] = None
            info["gpu"] = parts[0]
            info["driver"] = parts[2]
        return info

    # 退化路径：只用 torch（无 nvidia-smi 的容器里常见）
    try:
        import torch

        if torch.cuda.is_available():
            prop = torch.cuda.get_device_properties(0)
            info["gpu"] = prop.name
            info["gpu_mem_gb"] = round(prop.total_memory / float(2 ** 30), 1)
            info["driver"] = _run(["nvidia-smi", "--query-gpu=driver_version",
                                   "--format=csv,noheader"]) or "unknown"
    except Exception:
        pass
    return info


def clocks() -> Dict[str, Optional[int]]:
    """当前 SM / 显存 / SM 最高时钟，缺失为 None。
    峰值分母必须用 clocks.max.sm：实测读到 1890 与 2600，%peak 差 37%（11612 vs 15977 GFLOPS）"""
    out: Dict[str, Optional[int]] = {"clock_sm_mhz": None, "clock_mem_mhz": None,
                                     "clock_max_sm_mhz": None}
    raw = _run([
        "nvidia-smi",
        "--query-gpu=clocks.sm,clocks.mem,clocks.max.sm",
        "--format=csv,noheader,nounits",
    ])
    if not raw:
        return out
    parts = [p.strip() for p in raw.splitlines()[0].split(",")]
    for key, idx in (("clock_sm_mhz", 0), ("clock_mem_mhz", 1),
                     ("clock_max_sm_mhz", 2)):
        try:
            out[key] = int(parts[idx])
        except (ValueError, IndexError):
            out[key] = None
    return out


def lock_clocks(sm_mhz: int = 2100, mem_mhz: int = 10501) -> bool:
    """锁定 GPU 时钟，消除频率漂移导致的 5% 级方差。

    需要 root（Linux）或管理员（Windows）。失败只告警，不中断实验——
    但结果文件头会记录实际时钟，事后仍可判断数据是否可比。
    """
    ok_sm = _run(["nvidia-smi", f"--lock-gpu-clocks={sm_mhz},{sm_mhz}"], timeout=30)
    ok_mem = _run(["nvidia-smi", f"--lock-memory-clocks={mem_mhz},{mem_mhz}"], timeout=30)
    ok = ok_sm is not None and ok_mem is not None
    if not ok:
        print(
            "[WARN] 时钟锁定失败（通常是非 root / WSL2 受限）。"
            "结果可复现性下降，请确认 CSV 头部的 clock_sm_mhz 前后一致。",
            file=sys.stderr,
        )
        print(
            "[HINT] WSL2 下 nvidia-smi 多数子命令不可用，建议 Linux 双系统或云单卡环境，"
            "这也是 ncu 采集的同一前置条件。",
            file=sys.stderr,
        )
    return ok


def reset_clocks() -> None:
    _run(["nvidia-smi", "--reset-gpu-clocks"], timeout=30)
    _run(["nvidia-smi", "--reset-memory-clocks"], timeout=30)


def set_seed(seed: int = DEFAULT_SEED) -> None:
    """固定 python / numpy / torch（含 CUDA）随机源。"""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        # 归约顺序确定性：benchmark 不需要，精度对齐需要
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass


def collect(extra: Optional[Dict[str, Any]] = None,
            seed: int = DEFAULT_SEED) -> Dict[str, Any]:
    """采集完整环境指纹，键序与 HEADER_KEYS 一致。"""
    info: Dict[str, Any] = {}
    info.update(gpu_info())
    info.update(clocks())
    info["cuda"] = None
    info["torch"] = _pkg_version("torch")
    info["triton"] = _pkg_version("triton")
    info["vllm"] = _pkg_version("vllm")
    try:
        import torch

        info["cuda"] = torch.version.cuda
        if info["torch"] is None:
            info["torch"] = torch.__version__
    except Exception:
        pass
    info["seed"] = seed

    ordered = {k: info.get(k) for k in HEADER_KEYS}
    # 主机名会随 results/*.csv 一起入库并公开，默认脱敏为 "local"。
    # 需要区分多台机器时设 BENCH_HOST_LABEL=<标签>（如 a100-node0），
    # 不要把真实主机名写进 CSV —— 配合 GPU 型号与版本足以指纹化一台机器。
    ordered["host"] = os.environ.get("BENCH_HOST_LABEL", "local")
    ordered["platform"] = f"{platform.system()}-{platform.release()}"
    ordered["collected_at"] = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    if extra:
        ordered.update(extra)
    return ordered


def format_header(info: Dict[str, Any]) -> str:
    """单行版本，用于日志与图片脚注。"""
    return " | ".join(f"{k}={info.get(k)}" for k in HEADER_KEYS)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="打印/校验环境指纹")
    ap.add_argument("--print", action="store_true", help="打印 JSON 与单行摘要")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--lock-clocks", nargs=2, type=int, metavar=("SM", "MEM"),
                    help="尝试锁定时钟，例如 --lock-clocks 2100 10501")
    args = ap.parse_args(argv)

    set_seed(args.seed)
    if args.lock_clocks:
        lock_clocks(*args.lock_clocks)

    info = collect(seed=args.seed)
    if args.print:
        print(json.dumps(info, indent=2, ensure_ascii=False))
        print("# env " + format_header(info))
    if info["gpu"] is None:
        print("[WARN] 未检测到 GPU：GPU 用例将 skip，结果文件不会产生性能数字",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
