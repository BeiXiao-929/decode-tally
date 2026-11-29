"""带 patch 的 vLLM 启动器。先 apply() 再透传参数，顺序反了等于没挂。"""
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
