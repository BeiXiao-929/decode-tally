"""benchmarks/baseline_matrix.py —— 基线宽表（模型 × 精度 × batch × 输入长度）。

文件职责
--------
产出「唯一参照表」：后续任何优化的收益，都必须回到这张表上算差值。
每一行是一个 (模型, 精度, batch, 输入长度) 组合，记录：
    吞吐 tokens/s、TPOT(ms/token)、TTFT(ms)、显存峰值(GB)、是否 enforce_eager、
    vLLM 版本、以及本次运行的完整环境指纹（写在 CSV 头部）

为什么用 prompt_token_ids 而不是文本
------------------------------------
输入长度是这张表的一个维度，必须精确。用文本反推 token 数会引入 ±3% 的抖动，
而 B=1 场景下 TPOT 的收益只有 5%–15%，抖动足以吞掉结论。

测不到的指标一律写 __FILL__
--------------------------
vLLM 不同版本的 RequestOutput.metrics 字段不同。缺失时写 __FILL__ 并在终端
告警，**绝不根据总时长反推 TPOT**——那不是测量，是估算。

用法
----
    python -m benchmarks.baseline_matrix --model /models/Qwen2.5-7B-Instruct
    python -m benchmarks.baseline_matrix --model ... --batches 1,8 --dry-run

TODO
----
[ ] 支持 AWQ 4bit（需要另一个模型路径，用 --model-awq 传入，避免混测）
[ ] 支持 prefix caching 命中率控制（当前强制关闭，保证与优化后可比）
[ ] 增加 --repeat 3 取中位数，当前单次运行（长跑成本高）
[ ] 把 nsys 的 kernel 总数与 Elementwise 占比并入本表（需先跑 profiling）

验收标准
--------
- CSV 覆盖全部矩阵组合，无缺失格；缺失组合必须显式写 __FILL__ 而不是跳过
- 同一配置连跑两次，吞吐差异 < 5%
- 无 vLLM 或无 MODEL_PATH 时 exit 0 并打印设置方法（不产生假数据）
"""
from __future__ import annotations

import argparse
import os
import random
import sys
from typing import Any, Dict, List, Optional

from common import io
from common.env import DEFAULT_SEED, collect, set_seed


def build_prompt_token_ids(vocab_size: int, n: int, seed: int) -> List[int]:
    rng = random.Random(seed)
    return [rng.randrange(100, max(101, vocab_size - 100)) for _ in range(n)]


def measure(llm, tokenizer_vocab: int, batch: int, input_len: int,
            out_len: int, seed: int) -> Dict[str, Any]:
    from vllm import SamplingParams

    prompts = [build_prompt_token_ids(tokenizer_vocab, input_len, seed + i)
               for i in range(batch)]
    sp = SamplingParams(max_tokens=out_len, temperature=0.0, ignore_eos=True)

    outs = llm.generate(prompt_token_ids=prompts, sampling_params=sp,
                        use_tqdm=False)

    row: Dict[str, Any] = {
        "batch": batch,
        "input_len": input_len,
        "out_len_target": out_len,
        "out_len_actual": sum(len(o.outputs[0].token_ids) for o in outs) / len(outs),
    }

    # 逐请求指标：字段名随 vLLM 版本变化，取不到就写 __FILL__
    ttfts, tpots = [], []
    for o in outs:
        m = getattr(o, "metrics", None)
        try:
            arrival = getattr(m, "arrival_time", None)
            first = getattr(m, "first_token_time", None)
            finished = getattr(m, "finished_time", None)
            n_out = len(o.outputs[0].token_ids)
            if arrival is not None and first is not None:
                ttfts.append((first - arrival) * 1e3)
            if first is not None and finished is not None and n_out > 1:
                tpots.append((finished - first) * 1e3 / (n_out - 1))
        except Exception:
            pass

    row["ttft_ms"] = round(sum(ttfts) / len(ttfts), 3) if ttfts else io.FILL
    row["tpot_ms"] = round(sum(tpots) / len(tpots), 3) if tpots else io.FILL
    total_tokens = sum(len(o.outputs[0].token_ids) for o in outs)
    wall = max(
        (getattr(o.metrics, "finished_time", 0.0)
         for o in outs if getattr(o, "metrics", None)), default=0.0
    )
    # 没有 wall time 就不算吞吐，避免用估算值污染宽表
    row["throughput_tok_s"] = round(total_tokens / wall, 2) if wall else io.FILL
    row["peak_mem_gb"] = io.FILL
    return row


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="vLLM 基线宽表")
    ap.add_argument("--model", default=os.environ.get("MODEL_PATH", ""),
                    help="本地模型路径（也可用 MODEL_PATH 环境变量）")
    ap.add_argument("--batches", default="1,8,32")
    ap.add_argument("--input-lens", default="128,2048,8192")
    ap.add_argument("--out-len", type=int, default=128,
                    help="固定 128，保证 TPOT 统计口径一致")
    ap.add_argument("--enforce-eager", action="store_true",
                    help="基线必须显式记录该状态，eager 与 graph 不可混测")
    ap.add_argument("--gpu-mem-util", type=float, default=0.85)
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    set_seed(args.seed)
    batches = [int(b) for b in args.batches.split(",")]
    input_lens = [int(s) for s in args.input_lens.split(",")]

    try:
        import vllm

        version = getattr(vllm, "__version__", "unknown")
    except Exception as exc:
        print(f"[SKIP] 未安装 vllm（{exc}）。安装：pip install vllm==0.6.3.post1")
        return 0

    if not args.model or not os.path.isdir(args.model):
        print("[SKIP] 需要本地模型：--model /path/to/model 或 export MODEL_PATH=...")
        return 0

    if args.dry_run:
        print(f"vLLM {version} model={args.model}")
        for b in batches:
            for s in input_lens:
                print(f"  batch={b:<3} input_len={s:<5} out_len={args.out_len}")
        return 0

    if not __import__("torch").cuda.is_available():
        print("[SKIP] 需要 CUDA 设备")
        return 0

    from vllm import LLM

    llm = LLM(model=args.model,
              enforce_eager=args.enforce_eager,
              gpu_memory_utilization=args.gpu_mem_util,
              max_model_len=max(input_lens) + args.out_len + 8,
              enable_prefix_caching=False,   # 关闭，否则命中率会污染 TPOT 对比
              disable_log_stats=True,
              seed=args.seed)
    vocab = llm.get_tokenizer().vocab_size

    rows: List[Dict[str, Any]] = []
    for b in batches:
        for s in input_lens:
            print(f"[run] batch={b} input_len={s} ...", flush=True)
            row = measure(llm, vocab, b, s, args.out_len, args.seed)
            row.update({"model": os.path.basename(args.model.rstrip("/")),
                        "dtype": "float16", "vllm": version,
                        "enforce_eager": args.enforce_eager})
            rows.append(row)

    env = collect(seed=args.seed, extra={"module": "benchmarks.baseline_matrix",
                                         "model": os.path.basename(args.model.rstrip("/")),
                                         "vllm": version})
    out = io.write_csv(io.result_path("baseline", args.out), rows, env,
                       extra_meta={"out_len": args.out_len,
                                   "enforce_eager": args.enforce_eager,
                                   "prefix_caching": False})
    print(f"\n写出 {out}")
    if any(r["tpot_ms"] == io.FILL for r in rows):
        print("[WARN] 有组合的 TPOT 未取到（vLLM 版本 metrics 字段不同）："
              "该格保持 __FILL__，不要用总时长反推。", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
