"""tools/count_launches.py —— 数「每次调用提交了几次 kernel launch」。

为什么需要这个工具
------------------
WSL2 的 CUPTI 不上报 *kernel activity*（ncu 报 ERR_NVGPUCTRPERM，nsys 的
`cuda_gpu_kern_sum` 直接 SKIPPED），但 *API activity* 是通的。融合算子的论证
核心本来就是"每步提交几次 launch"，这个数在 API 层，用 nsys 的
`cuda_api_sum` 报告能取到 `cudaLaunchKernel` 的次数。

所以流程是（每个 (算子, 实现) 单独一个进程，次数才能精确归属）：

    for op in rmsnorm rope swiglu; do
      for impl in baseline fused; do
        nsys profile -t cuda --force-overwrite true -o /tmp/l_${op}_${impl} \
            python -m tools.count_launches --op $op --impl $impl --iters 20
        nsys stats --report cuda_api_sum /tmp/l_${op}_${impl}.nsys-rep \
            | grep -i cudaLaunchKernel
      done
    done

每次调用的 kernel 数 = cudaLaunchKernel 次数 / (iters + warmup)。

边界（必须写进报告）
--------------------
- 这是**提交次数**，不是 kernel 执行时间；一次 launch 可能包含 grid 内多个 block，
  但对应一个 kernel，所以在本场景下次数 == kernel 数。
- 若 nsys 报告里连 cudaLaunchKernel 都没有，说明 API 层也被截断：该列写
  `N/A（WSL 无 CUPTI 事件）`，不要按代码结构推断后当实测。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

from triton_ops import reference as R  # noqa: E402
from triton_ops.rmsnorm_residual import fused_add_rmsnorm  # noqa: E402
from triton_ops.rope import build_tables, fused_rope  # noqa: E402
from triton_ops.swiglu import fused_swiglu  # noqa: E402

DTYPE = torch.float16
HIDDEN, HEADS, HEAD_DIM, FFN = 4096, 28, 128, 18944


def build(op: str, n: int):
    """构造一次调用；返回 (fn, 名称)。与 triton_ops/benchmark.py 保持同形状。"""
    if op == "rmsnorm":
        x = torch.randn(n, HIDDEN, device="cuda", dtype=DTYPE)
        r = torch.randn_like(x)
        w = torch.randn(HIDDEN, device="cuda", dtype=DTYPE)
        return (lambda: R.baseline_add_rmsnorm(x, r, w),
                lambda: fused_add_rmsnorm(x, r, w))
    if op == "rope":
        cos, sin = build_tables(max_pos=2048, head_dim=HEAD_DIM,
                                device="cuda", dtype=DTYPE)
        pos = torch.randint(0, 2048, (n,), device="cuda")
        x = torch.randn(n, HEADS, HEAD_DIM, device="cuda", dtype=DTYPE)
        return (lambda: R.baseline_rope(x, cos.index_select(0, pos),
                                        sin.index_select(0, pos)),
                lambda: fused_rope(x, cos, sin, pos))
    if op == "swiglu":
        g = torch.randn(n, FFN, device="cuda", dtype=DTYPE)
        u = torch.randn_like(g)
        return (lambda: R.baseline_swiglu(g, u), lambda: fused_swiglu(g, u))
    raise SystemExit(f"未知 op：{op}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--op", required=True, choices=["rmsnorm", "rope", "swiglu"])
    ap.add_argument("--impl", required=True, choices=["baseline", "fused"])
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=20)
    args = ap.parse_args(argv)

    if not torch.cuda.is_available():
        print("[SKIP] 无 CUDA", file=sys.stderr)
        return 0

    base, fused = build(args.op, args.n)
    fn = base if args.impl == "baseline" else fused
    fn()
    torch.cuda.synchronize()
    for _ in range(args.warmup):
        fn()
    torch.cuda.synchronize()

    for _ in range(args.iters):
        fn()
    torch.cuda.synchronize()

    total = args.warmup + args.iters
    print(f"op={args.op} impl={args.impl} calls={total} "
          f"（用 nsys 的 cudaLaunchKernel 次数 ÷ {total} 即每次调用的 kernel 数）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
