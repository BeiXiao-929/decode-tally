"""vllm_integration/register_ops.py —— 用 torch.library 注册 custom op（含 fake/meta）。

文件职责
--------
1. 把 triton_ops 的三个融合算子注册成 PyTorch 一等公民：
       torch.ops.decode_kernels.fused_add_rmsnorm(x, residual, weight, eps)
       torch.ops.decode_kernels.fused_rope(x, cos, sin, position_ids)
       torch.ops.decode_kernels.fused_swiglu(gate, up)
2. 为每个 op 提供 **fake/meta 实现**：只推导 shape/dtype，不碰设备。
   这是 CUDA Graph 与 torch.compile 的入场券——没有它，图捕获阶段无法推导
   输出形状与 dtype，直接 graph break 或 raise。
3. 显式注册 autograd：推理场景不支持反向，但必须**明确报错**而不是静默返回 None。
   （vLLM 只做推理，但模型权重带 requires_grad=False，不注册会触发
     "custom op with no autograd" 的告警，埋下后面 capture 失败的伏笔。）

为什么走 custom op 而不是改模型源码
----------------------------------
见 docs/vllm_integration.md 的 ADR-002：不改上游可升级、错误边界清晰、
且迫使你理解 dispatch key / fake tensor / autograd 注册这三件事。

TODO
----
[ ] 增加 out= 变体（in-place 写调用方传入的缓冲区），进一步减少图内分配
[ ] 为 fused_rope 注册 vmap 规则（当前 torch.compile 走 fallback）
[ ] 增加 `torch.library.opcheck` 自检用例（验证 fake 实现与真实实现一致）
[ ] 若目标 vLLM 版本要求 register_fake 走 `impl` 的 "Meta" key，补一份兼容实现

验收标准
--------
- `python -m vllm_integration.register_ops --check` 三个 op 均可调用且 fake 推导正确
- `torch.library.opcheck(op, args)` 全绿（有卡机器上）
- 重复 import 不报 "already registered"（有幂等保护）
"""
# 注意：本文件**不能**加 `from __future__ import annotations`。
# 加了之后所有注解都会变成字符串（PEP 563），而 torch.library.custom_op 的
# schema 推导（infer_schema）不做字符串解析，会直接报
#   ValueError: Parameter x has unsupported type Tensor
#   ... Got func with signature (x: 'Tensor', ...)   ← 注意注解带引号
# 这是本文件唯一一处需要"注解必须是真对象"的地方，改回 postponed evaluation 会立刻复现。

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
# 注册后的 op 名。用于幂等判断与注册后自检，两处别写两份字符串。
OPS = ("fused_add_rmsnorm", "fused_rope", "fused_swiglu", "fused_swiglu_packed")
_REGISTERED = False


def _already_registered() -> bool:
    """是否四个 op 都真的在 dispatch 表里。

    坑（已踩）：`torch.ops.<ns>` 是**懒代理**——`getattr(torch.ops, "随便什么名字")`
    都会返回一个 `_OpNamespace` 对象，不会抛 AttributeError。所以按"命名空间存在"
    判断会让 `register()` 永远提前返回，op 一个都没注册；等到调用时才在
    `torch.ops.decode_kernels.fused_add_rmsnorm` 这一行炸出
    `'_OpNamespace' object has no attribute ...`，离原因已经很远。
    正确做法是逐个探测具体的 op。
    """
    ns = getattr(torch.ops, LIB_NS, None)
    if ns is None:
        return False
    return all(hasattr(ns, name) for name in OPS)


def _register_inference_only_autograd(op, backward) -> None:
    """给推理专用 op 挂一个"用了就报错"的反向。

    参数名在 torch 2.4 前后变过：老版本 `register_autograd(backward, kwargs=...)`，
    新版本去掉了 `kwargs`。为这点差异卡在版本上不值得，两种都试一次。
    """
    try:
        op.register_autograd(backward, kwargs={})
    except TypeError:
        op.register_autograd(backward)


def register(verbose: bool = True) -> None:
    """幂等注册三个 op。重复调用安全。"""
    global _REGISTERED
    if _REGISTERED or _already_registered():
        _REGISTERED = True
        return

    # ---------------------------------------------------------------- #
    # 1) Fused Residual Add + RMSNorm（两个输出：y 与写回的残差）
    # ---------------------------------------------------------------- #
    @torch.library.custom_op(f"{LIB_NS}::fused_add_rmsnorm", mutates_args=())
    def fused_add_rmsnorm(x: Tensor, residual: Tensor, weight: Tensor,
                          eps: float) -> Tuple[Tensor, Tensor]:
        return _add_rmsnorm(x, residual, weight, eps)

    @fused_add_rmsnorm.register_fake
    def _(x: Tensor, residual: Tensor, weight: Tensor, eps: float):
        # 只推导元信息：形状与 dtype 必须与真实实现严格一致，否则图捕获会错
        return torch.empty_like(x), torch.empty_like(residual)

    def _add_rmsnorm_backward(ctx, grad_y, grad_res):
        raise NotImplementedError(
            "decode_kernels::fused_add_rmsnorm 仅支持推理（vLLM 场景）。"
            "需要训练支持请实现反向：d/dx 与 d/dresidual 需要对 rrms 做链式回传。")

    _register_inference_only_autograd(fused_add_rmsnorm, _add_rmsnorm_backward)

    # ---------------------------------------------------------------- #
    # 2) Fused RoPE
    # ---------------------------------------------------------------- #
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

    # ---------------------------------------------------------------- #
    # 3) Fused SwiGLU
    # ---------------------------------------------------------------- #
    @torch.library.custom_op(f"{LIB_NS}::fused_swiglu", mutates_args=())
    def fused_swiglu(gate: Tensor, up: Tensor) -> Tensor:
        return _swiglu(gate, up)

    @fused_swiglu.register_fake
    def _(gate: Tensor, up: Tensor):
        return torch.empty_like(gate)

    def _swiglu_backward(ctx, grad):
        raise NotImplementedError("decode_kernels::fused_swiglu 仅支持推理。")

    _register_inference_only_autograd(fused_swiglu, _swiglu_backward)

    # ---------------------------------------------------------------- #
    # 4) Fused SwiGLU（packed 形式：[N, 2H]，vLLM gate_up_proj 的真实布局）
    #    单独注册而不复用上面那个，是因为 schema 不同（单入参 vs 双入参），
    #    fake 实现也必须分别写，否则形状推导会拿到错误的 hidden。
    # ---------------------------------------------------------------- #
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

    # 注册后自检：torch.library 的 API 在 2.4 前后有过变化，
    # 静默失败（装饰器执行了但 op 没进表）比报错更难查，所以这里直接断言。
    missing = [n for n in OPS if not hasattr(torch.ops.decode_kernels, n)]
    if missing:
        raise RuntimeError(
            f"[register] 注册后仍缺 {missing}（torch {torch.__version__}）："
            "torch.library.custom_op 的注册没有生效，检查是否被同名 op 占用。")

    _REGISTERED = True
    if verbose:
        print(f"[register] 已注册 {LIB_NS}::" + " / ".join(OPS))


# --------------------------------------------------------------------------- #
# 便捷封装：让 patch 层与测试都只依赖这一处
# --------------------------------------------------------------------------- #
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

    # fake 实现一致性：用 meta device 走一遍（不需要 GPU）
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
