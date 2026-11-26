"""benchmarks/http_bench.py —— 不依赖 vllm CLI 的服务层压测（纯 stdlib + 流式 SSE）。

为什么需要它
------------
`serve_bench.py` 走 `vllm bench serve`，但那要求 vLLM 装在同一环境里。当服务跑在
另一个环境（比如 Windows 侧或容器里）时，本机只有 HTTP 端口可用，此时仍要能测
TPOT / TTFT / 吞吐。本脚本只依赖 Python 标准库，任何能发 HTTP 的地方都能跑。

指标口径（与 vLLM 官方 bench 对齐，便于横向比较）
------------------------------------------------
- TTFT  = 请求发出 → 第一个带内容的 SSE chunk 到达
- TPOT  = (最后一个 chunk - 第一个 chunk) / (输出 chunk 数 - 1)
- tok/s = 总输出 token 数（按 chunk 计）/ 墙钟时间
- 输出长度用 `ignore_eos=true` 强制等于 --out-len，避免提前结束污染 TPOT

边界
----
- **输入长度是近似的**：没有 tokenizer 时就按字符数堆叠 prompt，只用于"每次请求
  的输入大致相同"。TPOT 对输入长度不敏感（它只测 decode 阶段），TTFT 敏感。
- 按 chunk 计 token，若服务端把多个 token 合并成一个 chunk，TPOT 会被高估。
  这是已知上限误差，写进报告时要说明。

用法
----
    python -m benchmarks.http_bench --model /models/Qwen3.5-4B-AWQ-4bit \
        --concurrency 1,8,16 --num-prompts 32 --out-len 128 --out results/e2e_base
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from common import io  # noqa: E402
from common.env import DEFAULT_SEED, collect, set_seed  # noqa: E402

PROMPT = ("请用中文逐句解释下面这段话的含义，不要重复原句，不要总结，"
          "每条一句话，尽量详细：" + "算子的访存带宽决定了 decode 阶段的性能上限。")


def one_request(url: str, model: str, out_len: int, timeout: float) -> Dict[str, Any]:
    """发一次流式请求，返回 ttft / tpot / tokens / 总时长。"""
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": out_len,
        "temperature": 0.0,
        "stream": True,
        "ignore_eos": True,
    }).encode("utf-8")
    req = urllib.request.Request(url, data=body, method="POST",
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    t_first: Optional[float] = None
    t_last = t0
    n = 0
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "ignore").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                delta = (chunk.get("choices") or [{}])[0].get("delta") or {}
                if delta.get("content"):
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    t_last = now
                    n += 1
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return {"ok": False, "err": str(exc)}

    if t_first is None or n == 0:
        return {"ok": False, "err": "没有收到内容 chunk"}
    ttft = (t_first - t0) * 1000
    # 只有 1 个 chunk 时 TPOT 无定义（分母为 0），记 0 并在报告里说明
    tpot = (t_last - t_first) * 1000 / (n - 1) if n > 1 else 0.0
    return {"ok": True, "ttft_ms": ttft, "tpot_ms": tpot,
            "tokens": n, "total_ms": (t_last - t0) * 1000}


def run_level(url: str, model: str, conc: int, prompts: int, out_len: int,
              timeout: float) -> Dict[str, Any]:
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=conc) as pool:
        results = list(pool.map(
            lambda _: one_request(url, model, out_len, timeout), range(prompts)))
    wall = time.perf_counter() - t0

    ok = [r for r in results if r.get("ok")]
    failed = len(results) - len(ok)
    tpot = [r["tpot_ms"] for r in ok]
    ttft = [r["ttft_ms"] for r in ok]
    toks = sum(r["tokens"] for r in ok)
    row: Dict[str, Any] = {
        "concurrency": conc,
        "num_prompts": prompts,
        "completed": len(ok),
        "failed": failed,
        "wall_s": round(wall, 3),
        "throughput_req_s": round(len(ok) / wall, 3) if wall else io.FILL,
        "throughput_tok_s": round(toks / wall, 2) if wall else io.FILL,
        "tpot_ms": round(statistics.median(tpot), 3) if tpot else io.FILL,
        "tpot_p90_ms": (round(statistics.quantiles(tpot, n=10)[8], 3)
                        if len(tpot) >= 10 else io.FILL),
        "ttft_ms": round(statistics.median(ttft), 3) if ttft else io.FILL,
        "out_len": out_len,
    }
    return row


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", required=True)
    ap.add_argument("--concurrency", default="1,8,16")
    ap.add_argument("--num-prompts", type=int, default=32)
    ap.add_argument("--out-len", type=int, default=128)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args(argv)

    set_seed(args.seed)
    url = f"http://{args.host}:{args.port}/v1/chat/completions"

    print(f"POST {url}  model={args.model}  out_len={args.out_len} "
          f"prompts={args.num_prompts}")
    print("提示：input 为固定短 prompt（~40 token），TPOT 只反映 decode 阶段。")
    rows: List[Dict[str, Any]] = []
    for conc in [int(c) for c in args.concurrency.split(",")]:
        print(f"  concurrency={conc} ...", end="", flush=True)
        row = run_level(url, args.model, conc, args.num_prompts,
                        args.out_len, args.timeout)
        rows.append(row)
        flag = "" if row["failed"] == 0 else f"  [{row['failed']} 失败]"
        print(f" TPOT {row['tpot_ms']} ms  TTFT {row['ttft_ms']} ms  "
              f"{row['throughput_tok_s']} tok/s{flag}")

    env = collect(seed=args.seed, extra={"module": "benchmarks.http_bench",
                                         "model": args.model,
                                         "server": f"{args.host}:{args.port}"})
    out = io.write_csv(io.result_path("serve", args.out), rows, env,
                       extra_meta={"out_len": args.out_len,
                                   "num_prompts": args.num_prompts,
                                   "input": "fixed-short-prompt"})
    print(f"\n写出 {out}")
    print("| concurrency | rps | tok/s | TPOT ms | TPOT p90 | TTFT ms | failed |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['concurrency']} | {r['throughput_req_s']} | {r['throughput_tok_s']} "
              f"| {r['tpot_ms']} | {r['tpot_p90_ms']} | {r['ttft_ms']} | {r['failed']} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
