"""挂载前后一致性验证：op 层数值 + fake 推导，CPU 就能跑。"""
from __future__ import annotations

import os
from typing import Any, Dict, Optional

import pytest

torch = pytest.importorskip("torch")

from common import io
from common.env import collect, set_seed
from triton_ops import reference as R
from triton_ops.rope import build_tables
from vllm_integration.register_ops import op_add_rmsnorm, op_rope, op_swiglu_packed

MODEL_PATH = os.environ.get("MODEL_PATH", "")
HAS_VLLM = True
try:
    import vllm  # noqa: F401
except Exception:
    HAS_VLLM = False

PROMPT = "Explain why decoding is memory-bound in one sentence:"


# --------------------------------------------------------------------------- #
# 第一层：op 数值与 fake 推导（无 GPU 也能跑）
# --------------------------------------------------------------------------- #
def test_op_matches_reference_cpu():
    torch.manual_seed(0)
    x = torch.randn(4, 512)
    r = torch.randn(4, 512)
    w = torch.randn(512)
    y, s = op_add_rmsnorm(x, r, w, 1e-6)
    y_ref, s_ref = R.ref_add_rmsnorm(x, r, w)
    torch.testing.assert_close(y, y_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(s, s_ref, rtol=1e-5, atol=1e-5)


def test_op_packed_swiglu_matches_reference_cpu():
    torch.manual_seed(0)
    gate = torch.randn(4, 128) * 2
    up = torch.randn(4, 128)
    packed = torch.cat([gate, up], dim=-1)
    out = op_swiglu_packed(packed)
    torch.testing.assert_close(out, R.ref_swiglu(gate, up), rtol=1e-5, atol=1e-5)


def test_fake_impl_shapes_on_meta():
    """fake 实现必须在 meta device 上可推导，否则 CUDA Graph 直接 break。"""
    m = torch.empty(7, 1024, device="meta")
    y, s = op_add_rmsnorm(m, m, torch.empty(1024, device="meta"), 1e-6)
    assert y.device.type == "meta" and s.device.type == "meta"
    assert y.shape == (7, 1024) and s.shape == (7, 1024)

    out = op_swiglu_packed(torch.empty(7, 2048, device="meta"))
    assert out.shape == (7, 1024)

    ro = op_rope(
        torch.empty(7, 8, 64, device="meta"),
        torch.empty(32, 32, device="meta"),
        torch.empty(32, 32, device="meta"),
        torch.empty(7, dtype=torch.long, device="meta"),
    )
    assert ro.shape == (7, 8, 64)


def test_patch_rope_gqa_with_mock_module(monkeypatch):
    """用轻量 mock 验证 GQA（num_heads != num_kv_heads）下 RoPE patch 与 restore。"""
    import sys
    import types
    from vllm_integration import monkey_patch as mp

    class _DummyRotary:
        def __init__(self, head_size=64, max_pos=32):
            self.head_size = head_size
            self.rotary_dim = head_size
            self.is_neox_style = True
            cos, sin = build_tables(max_pos=max_pos, head_dim=head_size)
            self.cos_sin_cache = torch.cat([cos, sin], dim=-1)

        def forward(self, positions, query, key=None):
            raise RuntimeError("应走 monkey_patch 分支而非原始 forward")

    fake_pkg = types.ModuleType("vllm")
    fake_me = types.ModuleType("vllm.model_executor")
    fake_layers = types.ModuleType("vllm.model_executor.layers")
    fake_rope_mod = types.ModuleType("vllm.model_executor.layers.rotary_embedding")
    fake_rope_mod.RotaryEmbedding = _DummyRotary
    for name, mod in [
        ("vllm", fake_pkg),
        ("vllm.model_executor", fake_me),
        ("vllm.model_executor.layers", fake_layers),
        ("vllm.model_executor.layers.rotary_embedding", fake_rope_mod),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)

    assert mp.patch_rope() is True
    try:
        rot = _DummyRotary(head_size=64, max_pos=32)
        pos = torch.tensor([0, 3, 7, 15])
        q = torch.randn(4, 8 * 64)
        k = torch.randn(4, 2 * 64)  # GQA: 8 query heads vs 2 kv heads
        qo, ko = rot.forward(pos, q, k)
        assert qo.shape == q.shape and ko.shape == k.shape
        cos, sin = rot.cos_sin_cache[:, :32], rot.cos_sin_cache[:, 32:]
        torch.testing.assert_close(
            qo.reshape(4, 8, 64),
            R.ref_rope(q.reshape(4, 8, 64), cos.index_select(0, pos), sin.index_select(0, pos)),
            rtol=1e-5, atol=1e-5,
        )
        torch.testing.assert_close(
            ko.reshape(4, 2, 64),
            R.ref_rope(k.reshape(4, 2, 64), cos.index_select(0, pos), sin.index_select(0, pos)),
            rtol=1e-5, atol=1e-5,
        )
    finally:
        mp.restore()
        assert not hasattr(_DummyRotary, "__decode_kernels_patched__")


# --------------------------------------------------------------------------- #
# 第二层：vLLM 端到端 logits / 贪心对齐
# --------------------------------------------------------------------------- #
def _require_vllm():
    if not HAS_VLLM:
        pytest.skip("未安装 vllm：跳过端到端对齐（pip install vllm==0.6.3.post1）")
    if not MODEL_PATH or not os.path.isdir(MODEL_PATH):
        pytest.skip("未设置 MODEL_PATH 或目录不存在："
                    "export MODEL_PATH=/path/to/Qwen2.5-7B-Instruct")
    if not torch.cuda.is_available():
        pytest.skip("端到端对齐需要 CUDA 设备")


def _gen(model: str, prompts: list[str], max_tokens: int,
         logprobs: Optional[int] = None) -> list[Any]:
    from vllm import LLM, SamplingParams

    llm = LLM(model=model, enforce_eager=True, gpu_memory_utilization=0.85,
              max_model_len=2048, seed=0, disable_log_stats=True)
    sp = SamplingParams(max_tokens=max_tokens, temperature=0.0,
                        logprobs=logprobs, ignore_eos=True)
    return llm.generate(prompts, sp, use_tqdm=False)


def _topk_logprobs(out) -> Dict[int, float]:
    lp = out.outputs[0].logprobs
    if not lp:
        return {}
    step0 = lp[0] or {}
    return {int(tid): float(v.logprob) for tid, v in step0.items()}


@pytest.mark.vllm
def test_greedy_tokens_and_logprobs_alignment():
    _require_vllm()
    from vllm_integration.monkey_patch import apply, restore

    set_seed(0)
    base = _gen(MODEL_PATH, [PROMPT], max_tokens=32, logprobs=20)
    base_tokens = list(base[0].outputs[0].token_ids)
    base_lp = _topk_logprobs(base[0])

    mounted = apply(enable_logging=True)
    if not mounted:
        pytest.skip("patch 未挂载成功（vLLM 版本不匹配？），无法验证端到端一致性")
    try:
        opt = _gen(MODEL_PATH, [PROMPT], max_tokens=32, logprobs=20)
    finally:
        restore()

    opt_tokens = list(opt[0].outputs[0].token_ids)
    opt_lp = _topk_logprobs(opt[0])

    # (a) 贪心逐 token 一致
    if base_tokens != opt_tokens:
        first = next((i for i, (a, b) in enumerate(zip(base_tokens, opt_tokens))
                      if a != b), min(len(base_tokens), len(opt_tokens)))
        raise AssertionError(
            f"贪心输出在第 {first} 个 token 分歧：{base_tokens[first:first+3]} vs "
            f"{opt_tokens[first:first+3]}")

    # (b) top-20 logprob 差异
    common = set(base_lp) & set(opt_lp)
    assert common, "挂载前后 top-20 的 token 集合完全不相交，说明输出分布已崩"
    max_delta = max(abs(base_lp[t] - opt_lp[t]) for t in common)
    assert max_delta < 1e-2, f"max|Δlogprob|={max_delta:.3e} 超过 FP16 累加误差量级"

    env = collect(extra={"module": "test_logits", "model": os.path.basename(MODEL_PATH)})
    path = io.write_json(
        io.result_path("logits_diff", "results", ext="json"),
        {"env": env, "mounted": mounted, "max_abs_logprob_delta": max_delta,
         "greedy_tokens_match": base_tokens == opt_tokens,
         "n_tokens": len(base_tokens)},
    )
    print(f"[logits] max|Δ|={max_delta:.3e}，贪心一致，记录 {path}")
