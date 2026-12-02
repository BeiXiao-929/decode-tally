"""二分定位：分别只挂一个 patch，看贪心输出是否与基线一致。

跑三次（每次约 20 秒，8 GB 卡上不能并行）：
    python -m vllm_integration.diag_patch none     # 基线
    python -m vllm_integration.diag_patch rmsnorm  # 只挂 RMSNorm
    python -m vllm_integration.diag_patch swiglu   # 只挂 SiluAndMul

第一次和谁一致，说明那个 patch 是干净的；和谁不一致，那一个就是数值偏差的来源。
"""
from __future__ import annotations

import os
import sys

MODEL = os.environ.get("MODEL_PATH", "")
PROMPT = "Explain why LLM decoding is memory-bandwidth bound at batch size 1."


def gen(n_tokens: int = 8):
    from vllm import LLM, SamplingParams

    llm = LLM(model=MODEL, enforce_eager=True, gpu_memory_utilization=0.85,
              max_model_len=2048, seed=0, disable_log_stats=True)
    sp = SamplingParams(max_tokens=n_tokens, temperature=0.0, ignore_eos=True)
    out = llm.generate([PROMPT], sp, use_tqdm=False)
    return list(out[0].outputs[0].token_ids)


def main() -> int:
    if not MODEL:
        print("需要 MODEL_PATH", file=sys.stderr)
        return 2
    mode = sys.argv[1] if len(sys.argv) > 1 else "none"

    if mode != "none":
        from vllm_integration.monkey_patch import apply
        mounted = apply(only=mode, enable_logging=False)
        print(f"[diag] 挂载 {mode} -> {mounted}")

    tokens = gen()
    print(f"[diag] mode={mode} tokens={tokens}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
