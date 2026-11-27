"""benchmarks/http_bench.py —— 不依赖 vllm CLI 的服务层压测（纯 stdlib + 流式 SSE）。

为什么需要它
------------
`serve_bench.py` 走 `vllm bench serve`，但那要求 vLLM 装在同一环境里。当服务跑在
另一个环境（比如 Windows 侧、SGLang 或容器里）时，本机只有 HTTP 端口可用，此时仍要能测
TPOT / TTFT / 吞吐。本脚本只依赖 Python 标准库，任何能发 HTTP 的地方都能跑。

指标口径（与 vLLM / SGLang OpenAI 接口对齐）
--------------------------------------------
- TTFT  = 请求发出 → 第一个带内容的 SSE chunk 到达
- TPOT  = (最后一个 chunk - 第一个 chunk) / (输出 token 数 - 1)
- tok/s = 总输出 token 数 / 墙钟时间
- 优先使用流式末帧 `usage.completion_tokens`（via `stream_options.include_usage`），
  退回按内容 chunk 计数；避免服务端合并 chunk 时 TPOT 被高估
- 支持 `--input-lens` 与 `--out-len` 矩阵（如 `--out-len 64,128`），用于分离
  prefill（TTFT）与 decode（TPOT）随 batch/并发的瓶颈迁移

用法
----
    python -m benchmarks.http_bench --model Qwen3.5-4B-AWQ-4bit \
        --concurrency 1,2,4,8,16 --input-lens 128 --out-len 64,128 \
        --weight-gb 2.3 --out results/e2e_cb
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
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
_FILLER = "token "


def make_prompt(input_len: int) -> str:
    """input_len<=0 时返回固定短 prompt；>0 时按空格分词填充近似长度。"""
    if input_len <= 0:
        return PROMPT
    # 英文单音节词在常见 BPE tokenizer 中约 1 word ≈ 1 token，可作稳定可控的 prefill 负载
    prefix = "Explain why LLM prefill is compute-bound while decode is memory-bound. Context: "
    need = max(1, input_len - 16)
    return prefix + (_FILLER * need).strip()


def parse_sse_lines(lines: Any, t0: float) -> Dict[str, Any]:
    """解析流式 SSE 响应，返回 ttft / tpot / tokens / total_ms。"""
    t_first: Optional[float] = None
    t_last = t0
    chunk_tokens = 0
    usage_prompt: Optional[int] = None
    usage_completion: Optional[int] = None

    for raw in lines:
        line = (raw.decode("utf-8", "ignore") if isinstance(raw, (bytes, bytearray)) else raw).strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        try:
            chunk = json.loads(payload)
        except json.JSONDecodeError:
            continue
        usage = chunk.get("usage")
        if isinstance(usage, dict):
            if usage.get("prompt_tokens") is not None:
                usage_prompt = int(usage["prompt_tokens"])
            if usage.get("completion_tokens") is not None:
                usage_completion = int(usage["completion_tokens"])
        choice = (chunk.get("choices") or [{}])[0]
        delta = choice.get("delta") or {}
        text = delta.get("content") if delta else choice.get("text")
        if text:
            now = time.perf_counter()
            if t_first is None:
                t_first = now
            t_last = now
            chunk_tokens += 1

    n = usage_completion if (usage_completion is not None and usage_completion > 0) else chunk_tokens
    if t_first is None or n == 0:
        return {"ok": False, "err": "没有收到内容 chunk"}
    ttft = (t_first - t0) * 1000
    # 只有 1 个输出 token 时 TPOT 无定义（分母为 0），记 0 并在报告里说明
    tpot = (t_last - t_first) * 1000 / (n - 1) if n > 1 else 0.0
    return {
        "ok": True,
        "ttft_ms": ttft,
        "tpot_ms": tpot,
        "tokens": n,
        "prompt_tokens": usage_prompt,
        "total_ms": (t_last - t0) * 1000,
    }


def one_request(url: str, model: str, prompt: str, out_len: int, timeout: float,
                endpoint: str = "chat") -> Dict[str, Any]:
    """发一次流式请求，返回 ttft / tpot / tokens / 总时长。"""
    payload: Dict[str, Any] = {
        "model": model,
        "max_tokens": out_len,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": True,
    }
    if endpoint == "completions":
        payload["prompt"] = prompt
    else:
        payload["messages"] = [{"role": "user", "content": prompt}]

    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, method="POST",
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return parse_sse_lines(resp, t0)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return {"ok": False, "err": str(exc)}


def run_level(url: str, model: str, conc: int, prompts: int, input_len: int,
              out_len: int, timeout: float, endpoint: str = "chat",
              weight_gb: Optional[float] = None) -> Dict[str, Any]:
    prompt_text = make_prompt(input_len)
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=conc) as pool:
        results = list(pool.map(
            lambda _: one_request(url, model, prompt_text, out_len, timeout, endpoint),
            range(prompts),
        ))
    wall = time.perf_counter() - t0

    ok = [r for r in results if r.get("ok")]
    failed = len(results) - len(ok)
    tpot = [r["tpot_ms"] for r in ok]
    ttft = [r["ttft_ms"] for r in ok]
    ptoks = [r["prompt_tokens"] for r in ok if r.get("prompt_tokens") is not None]
    toks = sum(r["tokens"] for r in ok)
    med_tpot = statistics.median(tpot) if tpot else None
    row: Dict[str, Any] = {
        "concurrency": conc,
        "input_len_target": input_len if input_len > 0 else "short(~40)",
        "prompt_tokens_actual": round(statistics.median(ptoks), 1) if ptoks else io.FILL,
        "out_len": out_len,
        "num_prompts": prompts,
        "completed": len(ok),
        "failed": failed,
        "wall_s": round(wall, 3),
        "throughput_req_s": round(len(ok) / wall, 3) if wall else io.FILL,
        "throughput_tok_s": round(toks / wall, 2) if wall else io.FILL,
        "tpot_ms": round(med_tpot, 3) if med_tpot is not None else io.FILL,
        "tpot_p90_ms": (round(statistics.quantiles(tpot, n=10)[8], 3)
                        if len(tpot) >= 10 else io.FILL),
        "ttft_ms": round(statistics.median(ttft), 3) if ttft else io.FILL,
        "eff_bw_gbps": (round(weight_gb * 1e3 / med_tpot, 1)
                        if (weight_gb and med_tpot and med_tpot > 0) else io.FILL),
    }
    return row


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="纯 stdlib HTTP 服务层压测（vLLM / SGLang 通用）")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", required=True)
    ap.add_argument("--endpoint", default="chat", choices=["chat", "completions"],
                    help="chat=/v1/chat/completions; completions=/v1/completions（精确测 prefill 推荐）")
    ap.add_argument("--concurrency", default="1,8,16")
    ap.add_argument("--num-prompts", type=int, default=32)
    ap.add_argument("--input-lens", default="0",
                    help="逗号分隔输入长度；0 表示固定短 prompt（~40 token）")
    ap.add_argument("--out-len", default="128",
                    help="逗号分隔输出长度，如 64,128（用于控制 KV 增长混淆变量）")
    ap.add_argument("--weight-gb", type=float, default=None,
                    help="可选：模型权重体积 GB（如 4B AWQ=2.3），用于换算有效带宽")
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args(argv)

    set_seed(args.seed)
    path_suffix = "/v1/completions" if args.endpoint == "completions" else "/v1/chat/completions"
    url = f"http://{args.host}:{args.port}{path_suffix}"
    concs = [int(c) for c in args.concurrency.split(",") if c.strip()]
    in_lens = [int(x) for x in args.input_lens.split(",") if x.strip()]
    out_lens = [int(x) for x in args.out_len.split(",") if x.strip()]

    print(f"POST {url}  model={args.model}  in_lens={in_lens}  out_lens={out_lens}  prompts={args.num_prompts}")
    rows: List[Dict[str, Any]] = []
    for il in in_lens:
        for ol in out_lens:
            base_tput: Optional[float] = None
            for conc in concs:
                print(f"  in={il} out={ol} conc={conc} ...", end="", flush=True)
                row = run_level(url, args.model, conc, args.num_prompts,
                                il, ol, args.timeout, args.endpoint, args.weight_gb)
                tput = row["throughput_tok_s"]
                if base_tput is None and isinstance(tput, (int, float)) and tput > 0:
                    base_tput = float(tput)
                row["scaling_vs_c1"] = (round(float(tput) / base_tput, 2)
                                        if (base_tput and isinstance(tput, (int, float))) else io.FILL)
                rows.append(row)
                flag = "" if row["failed"] == 0 else f"  [{row['failed']} 失败]"
                print(f" TPOT {row['tpot_ms']} ms  TTFT {row['ttft_ms']} ms  "
                      f"{row['throughput_tok_s']} tok/s ({row['scaling_vs_c1']}x){flag}")

    env = collect(seed=args.seed, extra={"module": "benchmarks.http_bench",
                                         "model": args.model,
                                         "endpoint": args.endpoint,
                                         "server": f"{args.host}:{args.port}"})
    out = io.write_csv(io.result_path("serve", args.out), rows, env,
                       extra_meta={"input_lens": args.input_lens,
                                   "out_lens": args.out_len,
                                   "num_prompts": args.num_prompts})
    print(f"\n写出 {out}")
    print("| in_len | out_len | concurrency | tok/s | scale | TPOT ms | TTFT ms | eff_bw GB/s | failed |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['input_len_target']} | {r['out_len']} | {r['concurrency']} | "
              f"{r['throughput_tok_s']} | {r['scaling_vs_c1']}x | {r['tpot_ms']} | "
              f"{r['ttft_ms']} | {r['eff_bw_gbps']} | {r['failed']} |")

    valid_tputs = [float(r["throughput_tok_s"]) for r in rows if isinstance(r["throughput_tok_s"], (int, float))]
    if len(valid_tputs) >= 2:
        ratio = max(valid_tputs) / max(min(valid_tputs), 1e-6)
        mode = "continuous batching 生效" if ratio >= 1.3 else "单流串行（max_num_seqs≈1，无 continuous batching）"
        print(f"\n并发模式判断：最高/最低吞吐比 = {ratio:.2f}× → {mode}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
