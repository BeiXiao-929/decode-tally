"""把 custom op 挂进 vLLM V1 主链路，restore() 做同进程 A/B。"""
# 两个硬约束：
# 1. 必须挂在被 CUDA Graph 捕获的前向内部。runner 层在 graph 外，挂那儿收益被 launch 吃掉
# 2. patch 必须发生在 LLM() 构造之前，模型会把原始 forward 固化进 layer
from __future__ import annotations

import argparse
import functools
import importlib
import os
from typing import Callable, List, Optional

import torch

from vllm_integration.register_ops import op_add_rmsnorm, op_swiglu_packed

_ORIGINALS: dict = {}
_PATCHED: List[str] = []


def _log(msg: str) -> None:
    print(f"[decode_kernels] {msg}", flush=True)


def patch_rmsnorm() -> bool:
    try:
        mod = importlib.import_module("vllm.model_executor.layers.layernorm")
    except Exception as exc:
        _log(f"跳过 RMSNorm：import 失败（{exc}）")
        return False

    cls = getattr(mod, "RMSNorm", None)
    if cls is None:
        _log("跳过 RMSNorm：模块中找不到 RMSNorm 类（vLLM 版本变化？）")
        return False
    if getattr(cls, "__decode_kernels_patched__", False):
        return True

    orig = cls.forward
    _ORIGINALS[("RMSNorm", "forward")] = orig

    @functools.wraps(orig)
    def forward(self, x: torch.Tensor, residual: Optional[torch.Tensor] = None):
        # 语义契约：residual 为 None 时上游返回单值，硬返回二元组会在第 1 层 shape mismatch
        if residual is None:
            return orig(self, x)
        weight = getattr(self, "weight", None)
        if weight is None:
            return orig(self, x, residual)
        eps = float(getattr(self, "variance_epsilon",
                            getattr(self, "eps", 1e-6)))
        y, new_residual = op_add_rmsnorm(x, residual, weight, eps)
        return y, new_residual

    cls.forward = forward
    cls.__decode_kernels_patched__ = True
    _PATCHED.append("RMSNorm.forward -> fused_add_rmsnorm")
    _log("已挂载 RMSNorm.forward -> decode_kernels::fused_add_rmsnorm")
    return True


def patch_silu_and_mul() -> bool:
    try:
        mod = importlib.import_module("vllm.model_executor.layers.activation")
    except Exception as exc:
        _log(f"跳过 SiluAndMul：import 失败（{exc}）")
        return False

    cls = getattr(mod, "SiluAndMul", None)
    if cls is None:
        _log("跳过 SiluAndMul：模块中找不到该类")
        return False
    if getattr(cls, "__decode_kernels_patched__", False):
        return True

    orig = cls.forward
    _ORIGINALS[("SiluAndMul", "forward")] = orig

    @functools.wraps(orig)
    def forward(self, x: torch.Tensor):
        # gate_up_proj 常态是 [num_tokens, 2*ffn] 二维，其余形状一律回落
        if x.dim() != 2 or x.shape[-1] % 2 != 0:
            return orig(self, x)
        return op_swiglu_packed(x)

    cls.forward = forward
    cls.__decode_kernels_patched__ = True
    _PATCHED.append("SiluAndMul.forward -> fused_swiglu_packed")
    _log("已挂载 SiluAndMul.forward -> decode_kernels::fused_swiglu_packed")
    return True


def patch_rope_documented() -> None:
    # RoPE 不自动挂：各版本 forward 签名不同，GQA 下 key 的 head 数还和 query 不一样
    _log(
        "RoPE 未自动挂载。方案：在 RotaryEmbedding.forward 里把 "
        "`query, key = apply_rotary_emb(query, key, cos, sin)` 之后的两处旋转"
        "替换为一次 fused_rope(query, cos_table, sin_table, positions)，"
        "并注意 key 的 head 数与 query 不同（GQA）。"
        "必须先确认该版本的 forward 签名与 cos/sin 是否已 gather 成 per-token 表。"
    )


def apply(enable_logging: bool = True,
          with_rope: bool = False) -> List[str]:
    if os.environ.get("DECODE_KERNELS_DISABLE") == "1":
        _log("DECODE_KERNELS_DISABLE=1，跳过挂载")
        return []
    ok: List[str] = []
    if patch_rmsnorm():
        ok.append("RMSNorm")
    if patch_silu_and_mul():
        ok.append("SiluAndMul")
    if with_rope:
        patch_rope_documented()
    if enable_logging:
        _log(f"挂载完成：{ok if ok else '无（vLLM 未安装或版本不匹配）'}")
        _log("注意：patch 必须发生在 LLM() 构造之前，否则模型已固化了原始 forward。")
    return ok


def restore() -> None:
    for (cls_name, meth), fn in list(_ORIGINALS.items()):
        mod_name = ("vllm.model_executor.layers.layernorm" if cls_name == "RMSNorm"
                    else "vllm.model_executor.layers.activation")
        try:
            mod = importlib.import_module(mod_name)
            cls = getattr(mod, cls_name)
            setattr(cls, meth, fn)
            if hasattr(cls, "__decode_kernels_patched__"):
                delattr(cls, "__decode_kernels_patched__")
        except Exception as exc:
            _log(f"还原 {cls_name}.{meth} 失败：{exc}")
    _ORIGINALS.clear()
    _PATCHED.clear()
    _log("已还原全部 patch")


def is_patched() -> bool:
    return len(_PATCHED) > 0


def patched_targets() -> List[str]:
    return list(_PATCHED)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="挂载/检查 vLLM custom op")
    ap.add_argument("--dry-run", action="store_true",
                    help="只检查能否定位到目标类，不实际替换")
    ap.add_argument("--with-rope", action="store_true", help="同时打印 RoPE 挂载方案")
    args = ap.parse_args(argv)

    try:
        import vllm  # noqa: F401

        _log(f"检测到 vLLM {getattr(vllm, '__version__', 'unknown')}")
    except Exception as exc:
        _log(f"未安装 vLLM（{exc}）：只能做 register_ops 的接口自检，"
             "端到端挂载需在装有 vLLM 的环境执行")
        return 0

    if args.dry_run:
        for name, mod, cls in [
            ("RMSNorm", "vllm.model_executor.layers.layernorm", "RMSNorm"),
            ("SiluAndMul", "vllm.model_executor.layers.activation", "SiluAndMul"),
        ]:
            try:
                m = importlib.import_module(mod)
                ok = hasattr(m, cls)
                _log(f"{name}: {'可定位' if ok else '找不到类'}（{mod}）")
            except Exception as exc:
                _log(f"{name}: import 失败（{exc}）")
        return 0

    apply(with_rope=args.with_rope)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
