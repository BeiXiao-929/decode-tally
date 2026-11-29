"""统一计时 harness。所有 benchmark 必须走 bench()，禁止各脚本自带一套计时。"""
from __future__ import annotations

import time
from typing import Any, Callable, Dict, Optional

import torch

_CUDA = torch.cuda.is_available()
_L2_BUF: Optional[torch.Tensor] = None


def cuda_available() -> bool:
    return _CUDA


def device() -> str:
    return "cuda" if _CUDA else "cpu"


def sync() -> None:
    if _CUDA:
        torch.cuda.synchronize()


def flush_l2(size_mb: int = 64) -> None:
    """写满一块缓冲，把 L2 里的热数据挤出去。"""
    global _L2_BUF
    if not _CUDA:
        return
    if _L2_BUF is None or _L2_BUF.numel() * _L2_BUF.element_size() < size_mb * 2 ** 20:
        _L2_BUF = torch.empty(int(size_mb * 2 ** 20 // 4), dtype=torch.float32,
                              device="cuda")
    _L2_BUF.zero_()


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return float("nan")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = q * (len(sorted_vals) - 1)
    lo, hi = int(idx), min(int(idx) + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


def bench(
    fn: Callable[[], Any],
    warmup: int = 20,
    iters: int = 100,
    flush: bool = False,
    label: str = "",
) -> Dict[str, Any]:
    """单次耗时分布（ms）。warmup 丢冷启动，iters 取中位数不取均值，前后各 synchronize。"""
    # warmup 同样要 flush，否则 warmup 阶段的热 L2 会污染第一轮计时
    for _ in range(warmup):
        if flush:
            flush_l2()
        fn()
    sync()

    times: list[float] = []
    if _CUDA:
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        for i in range(iters):
            if flush:
                flush_l2()
            starts[i].record()
            fn()
            ends[i].record()
        sync()
        times = [s.elapsed_time(e) for s, e in zip(starts, ends)]
        unit = "ms_cuda_event"
    else:
        for _ in range(iters):
            t0 = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t0) * 1e3)
        unit = "ms_wall"

    times_sorted = sorted(times)
    return {
        "label": label,
        "median_ms": _percentile(times_sorted, 0.50),
        "p10_ms": _percentile(times_sorted, 0.10),
        "p90_ms": _percentile(times_sorted, 0.90),
        "min_ms": times_sorted[0],
        "iters": iters,
        "warmup": warmup,
        "flush_l2": flush,
        "unit": unit,
    }


def gbytes_per_s(nbytes: float, ms: float) -> float:
    """有效带宽（GB/s），按 1e9 计，与 ncu 的 GB/s 口径一致。"""
    if ms <= 0:
        return float("nan")
    return nbytes / (ms * 1e-3) / 1e9


def tflops(flops: float, ms: float) -> float:
    if ms <= 0:
        return float("nan")
    return flops / (ms * 1e-3) / 1e12
