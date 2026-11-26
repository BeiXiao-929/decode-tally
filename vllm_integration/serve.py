"""vllm_integration/serve.py —— 带 patch 的 vLLM 服务启动器（A/B 的另一半）。

文件职责
--------
在起服务之前先 `apply()` 挂上融合算子，然后把参数原样透传给 vLLM 的 api_server。
没有它就没法做 A/B：`vllm serve` 是命令行入口，没有"启动前执行一段代码"的钩子。

用法
----
    # 基线（不挂 patch）
    vllm serve Qwen/Qwen2.5-1.5B-Instruct --dtype bfloat16 --max-model-len 2048

    # 优化（挂 patch）—— 只多一个 --from vllm_integration.serve
    python -m vllm_integration.serve \
        --model Qwen/Qwen2.5-1.5B-Instruct --dtype bfloat16 --max-model-len 2048

    # 想在同一个进程里临时关掉：DECODE_KERNELS_DISABLE=1

为什么用 runpy 而不是再起一个子进程
-----------------------------------
子进程会重新解释一遍，patch 完全丢失。runpy 在**当前解释器**里执行
vllm.entrypoints.openai.api_server 的 `__main__`，patch 才留在内存里。
argv 原样透传，所以 api_server 的参数解析一切照旧。

风险与边界
----------
- vLLM ≥ 0.7 里 `api_server` 的 `__main__` 可能被移除（改为 typer CLI）。
  真遇到时改用 `vllm.entrypoints.cli.main`，或用 sitecustomize 注入。
- 只挂 RMSNorm 与 SiluAndMul，RoPE 未自动挂（签名随版本变，见 monkey_patch 的 TODO）。
- 挂载失败不影响服务启动：`apply()` 会打印哪一项没挂上，指标准确性需自行确认。
"""
from __future__ import annotations

import os
import runpy
import sys

from vllm_integration.monkey_patch import apply, is_patched


def main() -> int:
    # 国内环境默认走 ModelScope，避免 HF 直连超时；已有环境变量时不覆盖
    os.environ.setdefault("VLLM_USE_MODELSCOPE", "True")

    mounted = apply()
    print(f"[serve] 已挂载 {len(mounted)} 个 patch 点：{mounted}", flush=True)
    print(f"[serve] is_patched() = {is_patched()}", flush=True)
    if not mounted:
        print("[serve] 警告：没有任何 patch 生效，这一轮跑出来的等价于基线", flush=True)

    runpy.run_module("vllm.entrypoints.openai.api_server", run_name="__main__")
    return 0


if __name__ == "__main__":
    sys.exit(main())
