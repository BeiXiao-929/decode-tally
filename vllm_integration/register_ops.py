"""注册 decode_kernels 的 4 个 custom op。缺 fake 实现，图捕获直接 break。"""
# 本文件不能加 `from __future__ import annotations`（限 torch 2.4.x）
# 2.4 的 infer_schema 直接比 param.annotation，字符串注解不在白名单
# 报错：Parameter x has unsupported type Tensor，签名里的 'Tensor' 带引号
# 2.6 起 infer_schema 会先把字符串注解 eval 回类型，这条限制随之消失；本项目锁 2.4.1

import argparse
import sys
from typing import Optional, Tuple

import torch
from torch import Tensor

from triton_ops.rmsnorm_residual import fused_add_rmsnorm as _add_rmsnorm
from triton_ops.rope import fused_rope as _rope
from triton_ops.swiglu import fused_swiglu as _swiglu
from triton_ops.swiglu import fused_swiglu_packed as _swiglu_packed

LIB_NS = "decode_kernels"
OPS = ("fused_add_rmsnorm", "fused_rope", "fused_swiglu", "fused_swiglu_packed")
_REGISTERED = False


def _already_registered() -> bool:
    # torch.ops.<ns> 是懒代理，getattr 任何名字都不抛
    # 按"命名空间存在"判断会让 register 永远提前 return，op 一个都没注册
    # 必须逐个探测具体 op
    ns = getattr(torch.ops, LIB_NS, None)
    if ns is None:
        return False
    return all(hasattr(ns, name) for name in OPS)


def _register_inference_only_autograd(op, backward) -> None:
    # torch 2.4 前后 register_autograd 的 kwargs 参数去掉了，两种都试
    try:
        op.register_autograd(backward, kwargs={})
    except TypeError:
        op.register_autograd(backward)


def register(verbose: bool = True) -> None:
    global _REGISTERED
    if _REGISTERED or _already_registered():
        _REGISTERED = True
        return

    @torch.library.custom_op(f"{LIB_NS}::fused_add_rmsnorm", mutates_args=())
    def fused_add_rmsnorm(x: Tensor, residual: Tensor, weight: Tensor,
                          eps: float) -> Tuple[Tensor, Tensor]:
        return _add_rmsnorm(x, residual, weight, eps)

    @fused_add_rmsnorm.register_fake
    def _(x: Tensor, residual: Tensor, weight: Tensor, eps: float):
        # 形状与 dtype 必须和真实实现严格一致，差一点图捕获就错
        return torch.empty_like(x), torch.empty_like(residual)

    def _add_rmsnorm_backward(ctx, grad_y, grad_res):
        raise NotImplementedError(
            "decode_kernels::fused_add_rmsnorm 仅支持推理（vLLM 场景）。"
            "需要训练支持请实现反向：d/dx 与 d/dresidual 需要对 rrms 做链式回传。")

    _register_inference_only_autograd(fused_add_rmsnorm, _add_rmsnorm_backward)

    @torch.library.custom_op(f"{LIB_NS}::fused_rope", mutates_args=())
    def fused_rope(x: Tensor, cos: Tensor, sin: Tensor,
                   position_ids: Tensor) -> Tensor:
        return _rope(x, cos, sin, position_ids)

    @fused_rope.register_fake
    def _(x: Tensor, cos: Tensor, sin: Tensor, position_ids: Tensor):
        return torch.empty_like(x)

    def _rope_backward(ctx, grad):
        raise NotImplementedError("decode_kernels::fused_rope 仅支持推理。")

    _register_inference_only_autograd(fused_rope, _rope_backward)

    @torch.library.custom_op(f"{LIB_NS}::fused_swiglu", mutates_args=())
    def fused_swiglu(gate: Tensor, up: Tensor) -> Tensor:
        return _swiglu(gate, up)

    @fused_swiglu.register_fake
    def _(gate: Tensor, up: Tensor):
        return torch.empty_like(gate)

    def _swiglu_backward(ctx, grad):
        raise NotImplementedError("decode_kernels::fused_swiglu 仅支持推理。")

    _register_inference_only_autograd(fused_swiglu, _swiglu_backward)

    # packed 版单独注册：单入参 vs 双入参，schema 不同
    # fake 也必须分开写，否则形状推导会拿错 hidden
    @torch.library.custom_op(f"{LIB_NS}::fused_swiglu_packed", mutates_args=())
    def fused_swiglu_packed(packed: Tensor) -> Tensor:
        return _swiglu_packed(packed)

    @fused_swiglu_packed.register_fake
    def _(packed: Tensor):
        n, two_h = packed.shape
        return packed.new_empty((n, two_h // 2))

    def _swiglu_packed_backward(ctx, grad):
        raise NotImplementedError("decode_kernels::fused_swiglu_packed 仅支持推理。")

    _register_inference_only_autograd(fused_swiglu_packed, _swiglu_packed_backward)

    # 静默失败（装饰器跑了但没进表）比报错难查，直接断言
    missing = [n for n in OPS if not hasattr(torch.ops.decode_kernels, n)]
    if missing:
        raise RuntimeError(
            f"[register] 注册后仍缺 {missing}（torch {torch.__version__}）："
            "torch.library.custom_op 的注册没有生效，检查是否被同名 op 占用。")

    _REGISTERED = True
    if verbose:
        print(f"[register] 已注册 {LIB_NS}::" + " / ".join(OPS))


def op_add_rmsnorm(x: Tensor, residual: Tensor, weight: Tensor,
                   eps: float = 1e-6) -> Tuple[Tensor, Tensor]:
    register(verbose=False)
    return torch.ops.decode_kernels.fused_add_rmsnorm(x, residual, weight, eps)


def op_rope(x: Tensor, cos: Tensor, sin: Tensor, position_ids: Tensor) -> Tensor:
    register(verbose=False)
    return torch.ops.decode_kernels.fused_rope(x, cos, sin, position_ids)


def op_swiglu(gate: Tensor, up: Tensor) -> Tensor:
    register(verbose=False)
    return torch.ops.decode_kernels.fused_swiglu(gate, up)


def op_swiglu_packed(packed: Tensor) -> Tensor:
    register(verbose=False)
    return torch.ops.decode_kernels.fused_swiglu_packed(packed)


def _check() -> int:
    register()
    x = torch.randn(4, 256)
    r = torch.randn(4, 256)
    w = torch.randn(256)
    y, s = op_add_rmsnorm(x, r, w)
    assert y.shape == x.shape and s.shape == x.shape, "fused_add_rmsnorm 形状错误"

    from triton_ops.rope import build_tables

    cos, sin = build_tables(max_pos=8, head_dim=64, dtype=torch.float32)
    xr = torch.randn(4, 2, 64)
    out = op_rope(xr, cos, sin, torch.arange(4))
    assert out.shape == xr.shape, "fused_rope 形状错误"

    g = torch.randn(4, 128)
    u = torch.randn(4, 128)
    o = op_swiglu(g, u)
    assert o.shape == g.shape, "fused_swiglu 形状错误"

    # 用 meta device 验 fake 推导，不需要 GPU
    try:
        m = torch.empty(4, 256, device="meta")
        ym, sm = op_add_rmsnorm(m, m, torch.empty(256, device="meta"), 1e-6)
        assert ym.device.type == "meta" and ym.shape == m.shape
        print("[check] fake/meta 推导 OK")
    except Exception as exc:
        print(f"[check] fake 推导失败（不影响推理，但会影响 CUDA Graph）：{exc}")
        return 1

    print("[check] 三个 op 注册与形状检查全部通过")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="注册 decode_kernels custom op")
    ap.add_argument("--check", action="store_true", help="注册并做形状/fake 自检")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    if args.check:
        return _check()
    register(verbose=not args.quiet)
    return 0


if __name__ == "__main__":
    sys.exit(main())
