"""vllm_integration/monkey_patch.py —— 把 custom op 挂进 vLLM V1 主链路。

文件职责
--------
在不修改 vLLM 源码的前提下，替换两个类的 forward：
    1. `vllm.model_executor.layers.layernorm.RMSNorm.forward`
       -> torch.ops.decode_kernels.fused_add_rmsnorm
    2. `vllm.model_executor.layers.activation.SiluAndMul.forward`
       -> torch.ops.decode_kernels.fused_swiglu_packed
并提供 restore()，让 A/B 对比只需切换一个开关（同一进程内可来回切）。

为什么是 monkey patch 而不是 fork 源码
-------------------------------------
ADR-002 的结论：侵入性低、升级只影响 patch 点、错误在 op 边界可见。
代价是必须自己保证签名与语义完全一致——尤其是 RMSNorm 在
`residual is None` 时返回单值、非 None 时返回二元组，这一条错了会
在模型第 1 层就 shape mismatch。

插入点必须落在 **被 CUDA Graph 捕获的模型前向内部**。runner 层
（gpu_model_runner 的前后处理）在 graph 外，挂在那里收益会被 launch 开销吃掉。

用法
----
    # 在 import vllm / 构造 LLM 之前执行
    from vllm_integration.monkey_patch import apply, restore
    mount = apply()            # 返回实际挂载成功的模块列表
    ...
    restore()                  # 需要跑基线时恢复

    # 自检（不需要真的起服务）
    python -m vllm_integration.monkey_patch --dry-run

TODO
----
[ ] RoPE 的 patch：各版本 `RotaryEmbedding.forward(positions, query, key, ...)` 签名不同，
    需要按 vLLM 版本做 signature 适配（当前只在文档里给出方案，不自动 patch）
[ ] 支持按模型白名单挂载（当前对所有模型生效，Llama/Qwen 已验证，其余需回归）
[ ] 增加 env 开关 `DECODE_KERNELS_DISABLE=1`，便于在同一个镜像里做 A/B
[ ] 挂载失败时输出**具体到类与方法**的诊断，而不是笼统的 ImportError

验收标准
--------
- apply() 后 `python -c "from vllm_integration.monkey_patch import is_patched; assert is_patched()"`
- restore() 后两次 forward 的输出与挂载前逐位一致（同 dtype、同权重）
- 任一 patch 失败不影响另一个，且返回列表里能看出哪个没挂上
"""
from __future__ import annotations

import argparse
import functools
import importlib
import os
from typing import Callable, List, Optional

import torch

from vllm_integration.register_ops import op_add_rmsnorm, op_swiglu_packed

# 保存原始方法，restore 时逐项还原；用 id(类) 做键，避免 reload 后错乱
_ORIGINALS: dict = {}
_PATCHED: List[str] = []


def _log(msg: str) -> None:
    print(f"[decode_kernels] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# Patch 1: RMSNorm（Residual Add + Norm 融合）
# --------------------------------------------------------------------------- #
def patch_rmsnorm() -> bool:
    """返回是否挂载成功。"""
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
        # 语义契约：residual 为 None 时上游返回单值，不能强行返回二元组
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


# --------------------------------------------------------------------------- #
# Patch 2: SiluAndMul（SwiGLU 融合，packed 布局）
# --------------------------------------------------------------------------- #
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
        # vLLM 的 gate_up_proj 输出形状是 [num_tokens, 2*ffn]，二维是常态；
        # 其他形状（含 3D）一律回落，避免在没验证的分支上改语义
        if x.dim() != 2 or x.shape[-1] % 2 != 0:
            return orig(self, x)
        return op_swiglu_packed(x)

    cls.forward = forward
    cls.__decode_kernels_patched__ = True
    _PATCHED.append("SiluAndMul.forward -> fused_swiglu_packed")
    _log("已挂载 SiluAndMul.forward -> decode_kernels::fused_swiglu_packed")
    return True


# --------------------------------------------------------------------------- #
# RoPE：只给方案不自动改（签名随版本变化，自动改的风险高于收益）
# --------------------------------------------------------------------------- #
def patch_rope_documented() -> None:
    _log(
        "RoPE 未自动挂载。方案：在 RotaryEmbedding.forward 里把 "
        "`query, key = apply_rotary_emb(query, key, cos, sin)` 之后的两处旋转"
        "替换为一次 fused_rope(query, cos_table, sin_table, positions)，"
        "并注意 key 的 head 数与 query 不同（GQA）。"
        "必须先确认该版本的 forward 签名与 cos/sin 是否已 gather 成 per-token 表。"
    )


# --------------------------------------------------------------------------- #
# 统一入口
# --------------------------------------------------------------------------- #
def apply(enable_logging: bool = True,
          with_rope: bool = False) -> List[str]:
    """挂载所有可挂载点，返回成功的清单（失败项不会出现在清单里）。"""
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
    """还原所有被替换的方法。"""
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
