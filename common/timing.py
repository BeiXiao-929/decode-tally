"""common/timing.py —— 统一计时 harness。

文件职责
--------
所有 benchmark 必须走这里的 bench()，禁止各脚本自带一套计时逻辑。原因：
测量方式的差异（是否同步、是否 flush L2、取均值还是中位数）足以造成 10% 级偏差，
而本项目的核心结论正是 5%–15% 的 TPOT 降幅，测量口径必须唯一。

- CUDA 路径：torch.cuda.Event 逐轮打点，前后 synchronize，报告中位数 + P10/P90
- CPU 路径：perf_counter，用于无卡机器的逻辑自检（不作为性能结论）
- 可选 flush_l2：每轮前写一遍 64MB 缓冲，避免上一轮的热数据留在 L2 抬高带宽
  （评价访存受限算子时默认开启，评价大 GEMM 时按需开启）

TODO
----
[ ] 增加 nvml 功耗采样，输出每轮功耗与 SM 时钟波动，用于剔除降频轮次
[ ] 增加 interleaved A/B 交替测量模式，消除长跑热衰减对前后对比的系统性偏差

验收标准
--------
- 同一 kernel 连续两次 bench() 的 median 差异 < 3%（锁频后）
- 返回字典必含 median_ms / p10_ms / p90_ms / min_ms / iters 五个键
- 无 CUDA 时 bench() 仍返回同结构结果，unit 字段为 "ms_wall"
"""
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
    """测量 fn 的单次耗时分布（毫秒）。

    纪律（与 docs/technical_report.md 3.1 节一致）：
      - warmup=20：丢弃冷启动；JIT/autotune 在 warmup 内完成
      - iters=100：取中位数而非均值，规避偶发降频与调度抖动
      - 前后各一次 synchronize，避免异步计时偏小
    """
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
