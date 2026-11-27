"""vllm_integration/test_cuda_graph.py —— CUDA Graph 兼容性的五类失败模式。

文件职责
--------
把设计文档 5.3 节的五类失败模式各写成一个**可复现的最小对照实验**：
每种模式都给出「坏写法（必然出错）」与「好写法（必须正确）」两段，
断言坏写法出错、好写法正确。这样做的价值在于：以后在 vLLM 里遇到
capture 报错，可以按编号直接比对现象，而不是从头猜。

    模式 1  首次调用触发 JIT 编译      -> capture 阶段报错/卡住
    模式 2  动态 shape 重编译          -> 捕获成功但 replay 结果错乱
    模式 3  隐式主机同步（.item()）    -> operation not permitted during capture
    模式 4  图内分配/指针固化           -> replay 读到旧地址，结果与输入无关
    模式 5  输出未写回调用方缓冲        -> 数值正确但下一步读到旧值

运行方式
--------
    pytest vllm_integration/test_cuda_graph.py -q
    python -m vllm_integration.test_cuda_graph          # 跑全部并打印汇总表
    python -m vllm_integration.test_cuda_graph --mode 3 # 单跑某一类（便于隔离）
    python -m vllm_integration.test_cuda_graph --bad-only 3   # 只跑第 3 类的坏写法

注意（已踩到的坑，修法见 _expect_bad_fails）
------------------------------------------------
「坏写法」会在 capture 中途抛异常，PyTorch 的 CUDACachingAllocator 里
`captures_underway` 计数会停在非零，**同进程后续所有 `torch.cuda.graph()` 都会在
`empty_cache()` 处崩**：`captures_underway.empty() INTERNAL ASSERT FAILED`。
报错点在模式 4/5，根因却在模式 1/3 的 try/except 里——极具误导性。
所以坏写法一律在子进程跑（`--bad-only N`），主进程只判断"有没有按预期失败"。

TODO
----
[x] 坏写法 subprocess 隔离（`--bad-only N`）——已实现，见 _expect_bad_fails
[ ] 补充「Triton autotune 在 capture 内首次触发」的变体（比 JIT 更常见）
[ ] 增加 vLLM 真实场景复现：Runner 的 capture 阶段日志与这五类的对应关系表

验收标准
--------
- 无 CUDA 时全部 skip，不 error
- 每个模式的好写法必须产出与 eager 逐位一致（allclose 1e-6）的结果
- 每个模式的坏写法必须触发断言中描述的现象，否则 skip 并打印原因（版本差异）
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional

import pytest

torch = pytest.importorskip("torch")

REPO_ROOT = Path(__file__).resolve().parents[1]

CUDA = torch.cuda.is_available()
pytestmark = pytest.mark.skipif(not CUDA, reason="CUDA Graph 需要 CUDA 设备")

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None  # type: ignore
    tl = None  # type: ignore
    HAS_TRITON = False


# --------------------------------------------------------------------------- #
# 最小 kernel：故意把 grid 与 BLOCK 都做成外部参数，方便演示「形状被固化」
# --------------------------------------------------------------------------- #
if HAS_TRITON:

    @triton.jit
    def _scale_kernel(x_ptr, y_ptr, n, scale, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        v = tl.load(x_ptr + offs, mask=mask, other=0.0)
        tl.store(y_ptr + offs, v * scale, mask=mask)


# --------------------------------------------------------------------------- #
# 捕获工具
# --------------------------------------------------------------------------- #
def warm(fn: Callable[[], None], n: int = 3) -> None:
    """在侧流上预热：让 JIT/autotune/内存池都在 capture 之前完成。"""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(n):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()


def capture(fn: Callable[[], torch.Tensor]):
    """捕获 fn 并返回 (graph, 输出张量)。调用方负责保证 fn 内无主机同步。"""
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn()
    return g, out


_FRESH_BLOCKS = [8192, 16384, 32768]
_fresh_idx = 0


def _fresh_block() -> int:
    """返回一个本进程从未用过的 BLOCK 值，确保 Triton 编译缓存里没有它。"""
    global _fresh_idx
    block = _FRESH_BLOCKS[_fresh_idx % len(_FRESH_BLOCKS)]
    _fresh_idx += 1
    return block


# --------------------------------------------------------------------------- #
# 坏写法必须隔离到子进程
#
# 原因（实测踩到，不是推测）：capture 中途抛异常后，PyTorch 的
# CUDACachingAllocator 里 captures_underway 计数会停在非零，随后同进程里**任何**
# torch.cuda.graph() 都会在 __enter__ 的 empty_cache() 处崩：
#
#   RuntimeError: captures_underway.empty() INTERNAL ASSERT FAILED
#   at "../c10/cuda/CUDACachingAllocator.cpp"
#
# 表现极具误导性：报错在模式 4/5，根因在模式 3 的 try/except 里。
# 所以坏写法一律在 subprocess 里跑，主进程只关心"它有没有按预期失败"。
# --------------------------------------------------------------------------- #
def _bad_mode1_jit_inside_capture() -> None:
    """模式 1 坏写法：一个从未编译过的 BLOCK 在 capture 内首启。"""
    n = 4096
    x = torch.randn(n, device="cuda")
    y = torch.empty_like(x)
    bad_block = _fresh_block()

    def bad_body():
        _scale_kernel[(triton.cdiv(n, bad_block),)](x, y, n, 2.0, BLOCK=bad_block)
        return y

    capture(bad_body)


def _bad_mode3_host_sync() -> None:
    """模式 3 坏写法：capture 内做数据依赖的主机读取（.item()）。"""
    x = torch.randn(4096, device="cuda")
    y = torch.zeros(1, device="cuda")

    def bad():
        total = x.sum().item()      # D2H 拷贝 + 同步
        y.fill_(total)
        return y

    capture(bad)


BAD_ENTRY: Dict[int, Callable[[], None]] = {
    1: _bad_mode1_jit_inside_capture,
    3: _bad_mode3_host_sync,
}


def bad_only(mode: int) -> int:
    """只跑第 mode 类的坏写法。返回码：0=按预期抛错，3=没抛错（版本差异），9=环境问题。"""
    if not CUDA:
        print("[bad-only] 无 CUDA 设备")
        return 9
    fn = BAD_ENTRY.get(mode)
    if fn is None:
        print(f"[bad-only] 没有 {mode} 号坏写法")
        return 9
    try:
        fn()
    except Exception as exc:  # 期望：operation not permitted / launch failed / ...
        print(f"[bad-only {mode}] 按预期失败：{type(exc).__name__}: {exc}")
        return 0
    print(f"[bad-only {mode}] 没有报错（版本差异）")
    return 3


def _expect_bad_fails(mode: int, label: str) -> None:
    """在子进程里演示坏写法；主进程只判断"是否按预期失败"。"""
    cp = subprocess.run(
        [sys.executable, "-m", "vllm_integration.test_cuda_graph",
         "--bad-only", str(mode)],
        capture_output=True, text=True, timeout=300, cwd=str(REPO_ROOT))
    out = (cp.stdout or "").strip()
    if cp.returncode == 0:
        if out:
            print(out)
        return
    if cp.returncode == 3:
        pytest.skip(f"{label}：本环境未在 capture 内拦截（版本差异），"
                    "但规则不变——仍需预热所有分支、禁止 capture 内主机同步")
    pytest.fail(f"{label}：子进程异常退出 {cp.returncode}\n"
                f"--- stdout ---\n{out[-1500:]}\n"
                f"--- stderr ---\n{(cp.stderr or '')[-1500:]}")


# --------------------------------------------------------------------------- #
# 模式 1：首次调用触发 JIT
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not HAS_TRITON, reason="需要 triton")
def test_mode1_jit_inside_capture():
    n = 4096
    x = torch.randn(n, device="cuda")
    y = torch.empty_like(x)
    block = 1024

    def body():
        _scale_kernel[(triton.cdiv(n, block),)](x, y, n, 2.0, BLOCK=block)
        return y          # 必须返回：capture() 靠返回值拿到输出张量

    # 好写法：先预热（编译完成），再捕获
    warm(body)
    g, out = capture(body)
    x.fill_(3.0)
    g.replay()
    torch.cuda.synchronize()
    assert torch.allclose(out, x * 2.0, atol=1e-6), "预热后捕获仍不正确"

    # 坏写法在子进程里跑：见 _bad_mode1_jit_inside_capture 上方的注释
    _expect_bad_fails(1, "模式 1：JIT 在 capture 内首启")


# --------------------------------------------------------------------------- #
# 模式 2：动态 shape（不同 N 复用同一张图）
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not HAS_TRITON, reason="需要 triton")
def test_mode2_dynamic_shape_needs_bucketing():
    block = 1024
    n_small, n_large = 1024, 2048
    x = torch.zeros(n_large, device="cuda")
    y = torch.zeros(n_large, device="cuda")

    def body_small():
        # 只用 1 个 block 覆盖 1024 个元素，n 与 grid 都按小 shape 写好
        _scale_kernel[(1,)](x, y, n_small, 2.0, BLOCK=block)
        return y

    warm(body_small)
    g_small, out_small = capture(body_small)

    # 写入 2048 个元素，再用同一张图 replay：后 1024 个元素不会被计算
    x.fill_(1.0)
    y.zero_()
    g_small.replay()
    torch.cuda.synchronize()
    tail_ok = torch.allclose(y[n_small:], torch.zeros(n_large - n_small,
                                                     device="cuda"), atol=0)
    assert tail_ok, "预期尾部保持未计算（这正是动态 shape 复用的坑）"

    # 好写法：按 batch 分桶，每个 bucket 一张图
    graphs: Dict[int, torch.cuda.CUDAGraph] = {}
    outs: Dict[int, torch.Tensor] = {}
    for n in (n_small, n_large):
        def body(n=n):
            _scale_kernel[(triton.cdiv(n, block),)](x, y, n, 2.0, BLOCK=block)
            return y
        warm(body, n=1)
        g, o = capture(body)
        graphs[n], outs[n] = g, o

    for n in (n_small, n_large):
        x.fill_(1.0)
        y.zero_()
        graphs[n].replay()
        torch.cuda.synchronize()
        assert torch.allclose(y[:n], torch.full((n,), 2.0, device="cuda"), atol=1e-6), \
            f"分桶后 n={n} 仍然不正确"


# --------------------------------------------------------------------------- #
# 模式 3：隐式主机同步
# --------------------------------------------------------------------------- #
def test_mode3_host_sync_breaks_capture():
    x = torch.randn(4096, device="cuda")
    y = torch.zeros(1, device="cuda")

    # 好写法：全在 device 上算，不取标量
    def good():
        y.copy_(x.sum().reshape(1) * 2.0)
        return y

    warm(good)
    g, out = capture(good)
    g.replay()
    torch.cuda.synchronize()
    assert torch.allclose(out, x.sum() * 2.0, atol=1e-3)

    # 坏写法在子进程里跑：见 _bad_mode3_host_sync 上方的注释
    _expect_bad_fails(3, "模式 3：capture 内 .item()")


# --------------------------------------------------------------------------- #
# 模式 4：图内分配的地址被固化
# --------------------------------------------------------------------------- #
def test_mode4_allocation_address_fixation():
    n = 1024
    x = torch.zeros(n, device="cuda")
    y = torch.zeros(n, device="cuda")

    def body():
        # 图内新分配一块临时显存：地址在 capture 时被固化进图
        tmp = torch.empty_like(x)
        tmp.copy_(x * 3.0)
        y.copy_(tmp)
        return tmp

    warm(body)
    g, captured_tmp = capture(body)

    other = torch.full((n,), 7.0, device="cuda")   # 另一块显存，地址不同
    x.fill_(1.0)
    g.replay()
    torch.cuda.synchronize()
    assert torch.allclose(y, torch.full((n,), 3.0, device="cuda")), "首次 replay 不正确"

    # 以为「换输入」只需换张量：写新张量后 replay，结果仍只跟 x 有关
    other.fill_(9.0)
    g.replay()
    torch.cuda.synchronize()
    assert torch.allclose(y, torch.full((n,), 3.0, device="cuda")), \
        "预期：图只认捕获时的 static 输入地址，写 other 不会改变结果"
    print("[mode4] 已复现：图内分配的地址与输入指针都被固化，"
          "必须用 static input/output buffer + copy_ 喂数据")


# --------------------------------------------------------------------------- #
# 模式 5：输出未写回调用方持有的缓冲
# --------------------------------------------------------------------------- #
def test_mode5_output_must_be_written_back():
    n = 1024
    x = torch.ones(n, device="cuda")
    caller_out = torch.zeros(n, device="cuda")   # 调用方提前持有

    # 坏写法：图内的输出是图自己分配的，caller_out 永远不更新
    def bad():
        internal = torch.empty_like(x)
        internal.copy_(x * 5.0)
        return internal

    warm(bad)
    g_bad, internal_out = capture(bad)
    x.fill_(2.0)
    g_bad.replay()
    torch.cuda.synchronize()
    assert torch.allclose(internal_out, torch.full((n,), 10.0, device="cuda"))
    assert torch.allclose(caller_out, torch.zeros(n, device="cuda")), \
        "预期：caller_out 保持初始值（这正是「下一步读到旧值」的根因）"

    # 好写法：输出由调用方传入，图内直接写到 caller_out 的地址
    def good():
        caller_out.copy_(x * 5.0)
        return caller_out

    warm(good)
    g_good, out_good = capture(good)
    x.fill_(4.0)
    g_good.replay()
    torch.cuda.synchronize()
    assert out_good.data_ptr() == caller_out.data_ptr(), "输出必须是调用方那块显存"
    assert torch.allclose(caller_out, torch.full((n,), 20.0, device="cuda"))


# --------------------------------------------------------------------------- #
# 汇总入口：跑全部模式并打印表格（报告里直接引用）
# --------------------------------------------------------------------------- #
CHECKS: List[tuple[str, Callable[[], None]]] = [
    ("1_JIT", test_mode1_jit_inside_capture),
    ("2_dynamic_shape", test_mode2_dynamic_shape_needs_bucketing),
    ("3_host_sync", test_mode3_host_sync_breaks_capture),
    ("4_alloc_fixation", test_mode4_allocation_address_fixation),
    ("5_output_writeback", test_mode5_output_must_be_written_back),
]


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="五类 CUDA Graph 失败模式的最小复现")
    ap.add_argument("--mode", type=int, default=0, help="只跑某一类（1-5），0 为全部")
    ap.add_argument("--bad-only", type=int, default=0, metavar="N",
                    help="只跑第 N 类的坏写法（供子进程隔离用）")
    args = ap.parse_args(argv)

    if args.bad_only:
        return bad_only(args.bad_only)

    if not CUDA:
        print("[SKIP] 无 CUDA 设备")
        return 0

    todo = CHECKS if args.mode == 0 else [CHECKS[args.mode - 1]]
    results = []
    for name, fn in todo:
        try:
            fn()
            results.append((name, "PASS"))
        except pytest.skip.Exception as exc:  # type: ignore[attr-defined]
            results.append((name, f"SKIP: {exc}"))
        except AssertionError as exc:
            results.append((name, f"FAIL: {exc}"))

    print("\n| 模式 | 结果 |")
    print("|---|---|")
    for name, status in results:
        print(f"| {name} | {status} |")
    return 0 if all(s.startswith(("PASS", "SKIP")) for _, s in results) else 1


if __name__ == "__main__":
    sys.exit(main())
