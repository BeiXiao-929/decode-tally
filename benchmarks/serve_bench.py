"""服务层压测，走 vllm bench serve 打真实 HTTP。
算力口径与本地 kernel 测的不能混着比"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from common import io
from common.env import DEFAULT_SEED, collect, set_seed


def run_one(args, concurrency: int, result_dir: Path) -> Optional[Dict[str, Any]]:
    out_file = result_dir / f"serve_c{concurrency}.json"
    cmd = [
        "vllm", "bench", "serve",
        "--backend", "openai",
        "--host", args.host, "--port", str(args.port),
        "--model", args.model,
        "--dataset-name", "random",
        "--random-input-len", str(args.input_len),
        "--random-output-len", str(args.out_len),
        "--num-prompts", str(args.num_prompts),
        "--max-concurrency", str(concurrency),
        "--save-result", "--result-dir", str(result_dir),
        "--result-filename", out_file.name,
        "--disable-tqdm",
    ]
    if args.extra:
        cmd += args.extra.split()
    print("[cmd] " + " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"[FAIL] 并发 {concurrency} 压测失败：\n{proc.stderr[-2000:]}",
              file=sys.stderr)
        return None
    if not out_file.exists():
        print(f"[WARN] 未找到结果文件 {out_file}，该行写 __FILL__", file=sys.stderr)
        return {"concurrency": concurrency, "completed": io.FILL,
                "failed": io.FILL, "tpot_ms": io.FILL, "ttft_ms": io.FILL,
                "throughput_req_s": io.FILL, "throughput_tok_s": io.FILL}
    raw = json.loads(out_file.read_text(encoding="utf-8"))
    return {
        "concurrency": concurrency,
        "completed": raw.get("completed", io.FILL),
        "failed": raw.get("failed", io.FILL),
        "tpot_ms": raw.get("mean_tpot_ms", io.FILL),
        "ttft_ms": raw.get("mean_ttft_ms", io.FILL),
        "throughput_req_s": raw.get("request_throughput", io.FILL),
        "throughput_tok_s": raw.get("output_throughput", io.FILL),
        "p99_tpot_ms": raw.get("p99_tpot_ms", io.FILL),
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="vLLM 服务层压测")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", required=True, help="服务端已加载的模型名（与 /v1/models 一致）")
    ap.add_argument("--concurrency", default="1,8,32")
    ap.add_argument("--num-prompts", type=int, default=64)
    ap.add_argument("--input-len", type=int, default=1024)
    ap.add_argument("--out-len", type=int, default=128)
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--extra", default="", help="透传给 vllm bench serve 的额外参数")
    args = ap.parse_args(argv)

    set_seed(args.seed)
    if shutil.which("vllm") is None:
        print("[SKIP] 未找到 vllm CLI。手工执行：\n"
              "  vllm serve $MODEL_PATH --dtype float16 --max-model-len 8192\n"
              "  vllm bench serve --backend openai --model $MODEL --dataset-name random \\\n"
              "      --random-input-len 1024 --random-output-len 128 --num-prompts 64")
        return 0

    concs = [int(c) for c in args.concurrency.split(",")]
    with tempfile.TemporaryDirectory() as td:
        result_dir = Path(td)
        rows = [r for r in (run_one(args, c, result_dir) for c in concs) if r]

    for r in rows:
        r.update({"model": args.model, "input_len": args.input_len,
                  "out_len": args.out_len, "num_prompts": args.num_prompts})
        if r.get("failed") not in (0, io.FILL):
            print(f"[WARN] 并发 {r['concurrency']} 有 {r['failed']} 个请求失败："
                  "该行数据不可用于结论", file=sys.stderr)

    env = collect(seed=args.seed, extra={"module": "benchmarks.serve_bench",
                                         "model": args.model})
    out = io.write_csv(io.result_path("serve", args.out), rows, env,
                       extra_meta={"input_len": args.input_len,
                                   "out_len": args.out_len,
                                   "num_prompts": args.num_prompts,
                                   "extra": args.extra or "none"})
    print(f"\n写出 {out}")
    print("| concurrency | rps | tok/s | TPOT ms | TTFT ms | failed |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['concurrency']} | {r['throughput_req_s']} | {r['throughput_tok_s']} "
              f"| {r['tpot_ms']} | {r['ttft_ms']} | {r['failed']} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
