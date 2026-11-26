#!/usr/bin/env bash
# tools/run_all.sh —— 一键跑完本项目所有「能自动跑」的实验，末尾自动回填 README。
#
# 跑不出来的三类（脚本不假装能跑）：
#   B 实现缺失：V3/V5/V7/V8 的 SGEMM —— kernel 还是骨架，跑了也没有证据
#   C 环境受限：ncu 硬件计数器（WSL2 无权限）、kernel 数（CUPTI 无事件）、7B 端到端（8 GB 显存装不下）
#   需外部服务：vLLM 端到端 TPOT（需先装 vLLM 与可放下的模型）
#
# 用法：
#   bash tools/run_all.sh              # 全套
#   SKIP_GEMM=1 bash tools/run_all.sh   # 跳过 SGEMM（没装 nvcc 时自动跳过）
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.
TS="$(date +%Y%m%d_%H%M%S)"
LOG="results/run_${TS}"
mkdir -p "$LOG"

step() { printf '\n=== %s ===\n' "$*"; }

step "[1/6] 环境指纹"
python -m common.env --print | tee "$LOG/env.txt"

step "[2/6] 三算子精度（CPU 参考层，必须先过）"
if python -m pytest triton_ops/test_precision.py -q 2>&1 | tee "$LOG/precision.txt" | tail -3; then
  echo "精度通过"
else
  echo "!! 精度未通过，后续性能数字无意义，停止。" >&2
  exit 2
fi

step "[3/6] 三算子性能（沿用既有口径 warmup 20 / iters 200，保证与 README 里的数据可比）"
python -m triton_ops.benchmark --n-list 1,8,32,128 --iters 200 \
  --no-kernel-count | tee "$LOG/ops.txt"

step "[4/6] SGEMM（V1 + cuBLAS）"
if [[ "${SKIP_GEMM:-0}" == "1" ]]; then
  echo "SKIP_GEMM=1，跳过"
elif ! command -v nvcc >/dev/null 2>&1; then
  echo "无 nvcc，跳过（装 cuda-toolkit-12-1 后再跑）"
else
  python -m cuda_gemm.benchmark --sizes 512,1024,2048 --versions v1,cublas \
    --iters 20 --repeats 3 | tee "$LOG/gemm.txt"
fi

step "[5/6] 出图"
python -m benchmarks.plot 2>&1 | tail -3 || echo "（无数据或缺 matplotlib，跳过）"

step "[6/6] 回填 README（只改 AUTO 标记之间）"
python -m tools.fill_tables | tee "$LOG/fill.txt"

printf '\n完成。CSV 在 results/，日志在 %s\n' "$LOG"
printf '下一步：把 %s/fill.txt 与 results/FILL_REPORT.md 发我，我更新判读文字。\n' "$LOG"
