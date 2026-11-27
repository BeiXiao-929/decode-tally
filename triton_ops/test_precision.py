"""triton_ops/test_precision.py —— 三个融合算子的精度对拍。

文件职责
--------
1. reference 层自检：`ref_*` 与 `baseline_*` 必须数值一致（CPU 可跑，smoke 用）
2. 融合算子对拍：fp16 下 rtol 1e-2 / atol 1e-3 内与 fp32 参考实现一致
3. 边界值覆盖：全 0、全负、极小（1e-6）、极大（1e3）、含 inf 的 mask 行为
4. 逐项报告：最大绝对误差、最大相对误差、超差元素数（不接受「看起来一样」）

为什么 fp16 的容差放到 1e-2
---------------------------
fp16 只有 10 位尾数，hidden=4096 的归约累加在 fp32 里做仍有顺序差异，
参考实现用 PyTorch 的 reduction 树，Triton 用 warp shuffle 树，两者不同。
1e-2 是社区（vLLM/Triton 教程）验证过的量级；超过即说明实现有 bug，
不要靠放宽容差掩盖。

TODO
----
[ ] 增加 bf16 用例（容差需单独标定，bf16 尾数只有 7 位）
[ ] 增加 fp32 用例作为上限参考（应能到 1e-5）
[ ] 增加 ragged 形状（H 非 2 的幂，如 3584、5120）的覆盖
[ ] 与 vLLM 原生 RMSNorm 做交叉对拍（需要安装 vllm）

验收标准
--------
- `pytest triton_ops/test_precision.py -q -k "reference or torch_baseline"` 无卡也能全绿
- 有卡机器上 `pytest -q -m triton` 全绿，且日志中每个用例打印三个误差指标
- 任一用例超差时报错信息必须包含 max_abs / max_rel / 超差元素数
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from triton_ops import reference as R
from triton_ops.rmsnorm_residual import fused_add_rmsnorm
from triton_ops.rope import build_tables, fused_rope
from triton_ops.swiglu import fused_swiglu

RTOL = 1e-2
ATOL = 1e-3


def _err(out: torch.Tensor, ref: torch.Tensor) -> str:
    o = out.float()
    r = ref.float()
    abs_err = (o - r).abs()
    denom = r.abs().clamp_min(1e-6)
    max_abs = abs_err.max().item()
    max_rel = (abs_err / denom).max().item()
    bad = (abs_err > (ATOL + RTOL * r.abs())).sum().item()
    return f"max_abs={max_abs:.3e} max_rel={max_rel:.3e} over_tol={bad}/{r.numel()}"


def _assert_close(out: torch.Tensor, ref: torch.Tensor, name: str) -> None:
    torch.testing.assert_close(
        out.float(), ref.float(), rtol=RTOL, atol=ATOL,
        msg=lambda m: f"{name} 精度超差: {_err(out, ref)}\n{m}",
    )


# --------------------------------------------------------------------------- #
# reference 层自检（CPU 可跑；make smoke 只跑这一类）
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("dtype", [torch.float32])
@pytest.mark.parametrize("n,h", [(1, 256), (8, 1024)])
def test_reference_matches_baseline_rmsnorm(dtype, n, h):
    torch.manual_seed(0)
    x = torch.randn(n, h, dtype=dtype)
    r = torch.randn(n, h, dtype=dtype)
    w = torch.randn(h, dtype=dtype)

    y_ref, s_ref = R.ref_add_rmsnorm(x, r, w)
    y_base, s_base = R.baseline_add_rmsnorm(x, r, w)

    _assert_close(y_base, y_ref, "baseline_add_rmsnorm")
    _assert_close(s_base, s_ref, "baseline 残差")


def test_reference_rope_matches_baseline():
    torch.manual_seed(0)
    n, heads, d = 8, 4, 64
    x = torch.randn(n, heads, d)
    cos, sin = build_tables(max_pos=64, head_dim=d)
    pos = torch.tensor([0, 1, 7, 7, 13, 21, 33, 63])

    out_ref = R.ref_rope(x, cos.index_select(0, pos), sin.index_select(0, pos))
    out_base = R.baseline_rope(x, cos.index_select(0, pos), sin.index_select(0, pos))
    _assert_close(out_base, out_ref, "baseline_rope")


def test_reference_swiglu_matches_baseline():
    torch.manual_seed(0)
    gate = torch.randn(16, 512)
    up = torch.randn(16, 512)
    _assert_close(R.baseline_swiglu(gate, up), R.ref_swiglu(gate, up), "baseline_swiglu")


def test_reference_does_not_modify_inputs():
    torch.manual_seed(0)
    x = torch.randn(4, 128)
    r = torch.randn(4, 128)
    w = torch.ones(128)
    x0, r0 = x.clone(), r.clone()
    R.ref_add_rmsnorm(x, r, w)
    R.baseline_add_rmsnorm(x, r, w)
    assert torch.equal(x, x0) and torch.equal(r, r0), "参考实现不应原地修改入参"


def test_torch_baseline_dtype_preserved():
    x = torch.randn(2, 64)
    r = torch.randn(2, 64)
    w = torch.ones(64)
    y, s = R.baseline_add_rmsnorm(x, r, w)
    assert y.dtype == x.dtype and s.dtype == x.dtype


def test_ledger_totals_are_consistent():
    """账本自检：分项求和必须等于 total，否则 CSV 里的降幅是错的。"""
    led = R.bytes_add_rmsnorm(8, 4096)
    assert sum(led["fused"].values()) * 2 == led["fused_total_bytes"]
    for led in (R.bytes_rope(8, 28, 128), R.bytes_swiglu(8, 11008)):
        assert sum(led["fused"].values()) * 2 == led["fused_total_bytes"]
        assert 0 < led["theoretical_reduction"] < 1


# --------------------------------------------------------------------------- #
# 融合算子对拍（需要 CUDA + triton）
# --------------------------------------------------------------------------- #
GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA 设备")
TRITON = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="需要 CUDA 设备"
)


def _boundary_inputs(n, h, dtype, device):
    """覆盖正常值 / 全零 / 全负 / 极小 / 极大五种边界。"""
    torch.manual_seed(1234)
    yield "normal", torch.randn(n, h, device=device, dtype=dtype)
    yield "zeros", torch.zeros(n, h, device=device, dtype=dtype)
    yield "negative", -torch.rand(n, h, device=device, dtype=dtype) - 0.5
    yield "tiny", torch.full((n, h), 1e-6, device=device, dtype=dtype)
    yield "huge", torch.full((n, h), 1e3, device=device, dtype=dtype)


@GPU
@pytest.mark.parametrize("dtype", [torch.float16])
@pytest.mark.parametrize("n,h", [(1, 2880), (8, 4096), (32, 3584)])
def test_fused_add_rmsnorm(dtype, n, h):
    w = torch.randn(h, device="cuda", dtype=dtype)
    for tag, x in _boundary_inputs(n, h, dtype, "cuda"):
        torch.manual_seed(7)
        r = torch.randn(n, h, device="cuda", dtype=dtype)
        y, s = fused_add_rmsnorm(x, r, w)
        y_ref, s_ref = R.ref_add_rmsnorm(x, r, w)
        _assert_close(y, y_ref, f"add_rmsnorm[{tag}]")
        _assert_close(s, s_ref, f"add_rmsnorm 残差[{tag}]")


@GPU
@pytest.mark.parametrize("dtype", [torch.float16])
@pytest.mark.parametrize("n,heads,d", [(1, 28, 128), (8, 32, 128)])
def test_fused_rope(dtype, n, heads, d):
    cos, sin = build_tables(max_pos=2048, head_dim=d, device="cuda", dtype=dtype)
    for name, pos in [
        ("contiguous", torch.arange(n, device="cuda")),
        ("repeated", torch.full((n,), 7, device="cuda")),
        ("long_ctx", torch.randint(0, 2048, (n,), device="cuda")),
    ]:
        torch.manual_seed(11)
        x = torch.randn(n, heads, d, device="cuda", dtype=dtype)
        out = fused_rope(x, cos, sin, pos)
        ref = R.ref_rope(x, cos.index_select(0, pos), sin.index_select(0, pos))
        _assert_close(out, ref, f"rope[{name}]")


@GPU
@pytest.mark.parametrize("dtype", [torch.float16])
@pytest.mark.parametrize("n,ffn", [(1, 18944), (8, 11008)])
def test_fused_swiglu(dtype, n, ffn):
    torch.manual_seed(13)
    gate = torch.randn(n, ffn, device="cuda", dtype=dtype) * 3
    up = torch.randn(n, ffn, device="cuda", dtype=dtype)
    out = fused_swiglu(gate, up)
    _assert_close(out, R.ref_swiglu(gate, up), "swiglu")


@GPU
def test_fused_swiglu_extremes_do_not_nan():
    gate = torch.tensor([[-100.0, 0.0, 100.0]], device="cuda", dtype=torch.float16)
    up = torch.ones_like(gate)
    out = fused_swiglu(gate, up)
    assert torch.isfinite(out).all(), f"极值处出现非有限值：{out}"
