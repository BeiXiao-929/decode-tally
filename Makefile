# =============================================================================
# llm-decode-kernels — 一键复现入口
#
# 约定：
#   - 所有命令在仓库根目录执行，PYTHONPATH=. 固定
#   - smoke 必须在无 GPU 的机器上也能跑通（跑 reference 层，跳过 GPU 用例）
#   - repro 是有序流水线：gemm → ops → plots → profiling 汇总
#   - 任何目标都不隐式联网、不下载模型（MODEL_PATH 由使用者提供）
# =============================================================================
PY        ?= python
NVCC      ?= nvcc
ARCH      ?= sm_89
SEED      ?= 1234
SIZES     ?= 512,1024,2048
# 骨架版本（v2/v4/v8）默认不跑：它们的 kernel 体还是 V1 逻辑，跑出来的数字会顶掉
# README 表里的「N/A（骨架）」，还会把倍数链的基数换错（V5 会被算成 6.09x）。
# 只想确认骨架能编译时：make bench-gemm GEMM_VERSIONS=v1,v2
GEMM_VERSIONS ?= v1,v3,v5,v6,v7
BATCHES   ?= 1,8,32
MODEL     ?= $(MODEL_PATH)

export PYTHONPATH := .
export PYTHONUNBUFFERED := 1

.DEFAULT_GOAL := help

.PHONY: help env smoke test test-gpu bench-gemm bench-ops bench-serve plots \
        ncu repro report clean distclean fill e2e synth launch run-all lint-eol

help:
	@echo "llm-decode-kernels"
	@echo ""
	@echo "  make env         打印环境指纹（GPU/驱动/CUDA/torch/triton/vllm/时钟）"
	@echo "  make smoke       30 秒自检：环境 + reference 正确性 + 工具链在位（无 GPU 可跑）"
	@echo "  make test        全部 pytest（GPU 用例自动 skip）"
	@echo "  make test-gpu    强制 GPU 用例（无卡会失败，用于确认环境真的就绪）"
	@echo "  make bench-gemm  CUDA 八版 SGEMM + cuBLAS 对比  -> results/cuda_gemm_*.csv"
	@echo "  make bench-ops   三个融合算子 vs PyTorch 串联  -> results/ops_*.csv"
	@echo "  make bench-serve vLLM 服务层压测矩阵           -> results/serve_*.csv"
	@echo "  make ncu         ncu 采集（需硬件计数器权限）  -> profiling/raw/"
	@echo "  make plots       全部图表                      -> results/*.png"
	@echo "  make repro       一键复现：gemm + ops + plots + 归因汇总 + 回填表格"
	@echo "  make report      nsys/ncu 归因表 + Markdown    -> results/attribution_*.md"
	@echo ""
	@echo "  补充目标（后加的，对应 tools/ 与端到端）"
	@echo "  make fill        读 results/*.csv 自动回填 README 的 AUTO 区块"
	@echo "  make e2e         HTTP 层压测（需已起服务，MODEL_PATH=服务端注册名）"
	@echo "  make synth       合成 decode 负载，算「每 token 省多少 ms」"
	@echo "  make launch      用 nsys API 层数 launch 次数（WSL 下唯一可得的 kernel 数替代）"
	@echo "  make run-all     全流程：smoke -> ops -> gemm -> e2e -> synth -> fill"
	@echo ""
	@echo "  make clean       清编译产物、缓存、中间文件（保留 results/*.csv）"
	@echo "  make distclean   clean + 删除 results 下全部产出"

env:
	@$(PY) -m common.env --print

smoke:
	@echo "== [1/4] 环境指纹 =="
	@$(PY) -m common.env --print || (echo "FAIL: common.env 不可用"; exit 1)
	@echo "== [2/4] reference 层正确性（CPU 可跑）=="
	@$(PY) -c "import torch" 2>/dev/null || (echo "FAIL: reference 对拍依赖 torch，没有它这一步会全 skip"; echo "      pip install torch --index-url https://download.pytorch.org/whl/cpu"; exit 1)
	@$(PY) -m pytest triton_ops/test_precision.py -q -k "reference or torch_baseline" || exit 1
	@echo "== [3/4] 工具链 =="
	@$(NVCC) --version >/dev/null 2>&1 && echo "nvcc: OK" || echo "nvcc: MISSING (cuda_gemm 无法编译，其余模块不受影响)"
	@which nsys >/dev/null 2>&1 && echo "nsys: OK" || echo "nsys: MISSING (profiling 模块跳过)"
	@which ncu  >/dev/null 2>&1 && echo "ncu:  OK" || echo "ncu:  MISSING (归因章节无硬件计数器证据，见 README「前置阻断项」)"
	@echo "== [4/4] 结果目录 =="
	@mkdir -p results build
	@echo "smoke: PASS"

test: lint-eol
	@$(PY) -c "import torch" 2>/dev/null || (echo "FAIL: 无 torch 时 pytest 会把用例全 skip 并返回 0，不能当通过"; echo "      pip install torch --index-url https://download.pytorch.org/whl/cpu"; exit 1)
	@$(PY) -m pytest -q --tb=short

test-gpu:
	@$(PY) -m pytest -q -m "gpu or triton"

# 行尾门禁：仓库里有 Makefile 与 .sh，Windows 编辑器把文件存成 CRLF 后
# bash 会报 "invalid option name"、make 会报 "missing separator"，
# 而且错误信息离真正原因很远。这条能在一秒内指到具体文件。
lint-eol:
	@$(PY) -m tools.lint_eol

bench-gemm:
	@mkdir -p results build
	@$(PY) -m cuda_gemm.benchmark --sizes $(SIZES) --seed $(SEED) --versions $(GEMM_VERSIONS)

bench-ops:
	@mkdir -p results
	@$(PY) -m triton_ops.benchmark --seed $(SEED) --out results

bench-serve:
	@mkdir -p results
	@test -n "$(MODEL)" || (echo "需要 MODEL_PATH=/path/to/model"; exit 1)
	@$(PY) -m benchmarks.baseline_matrix --model $(MODEL) --batches $(BATCHES) --seed $(SEED)

ncu:
	@bash cuda_gemm/ncu_collect.sh --arches $(ARCH)

plots:
	@$(PY) -m benchmarks.plot --results results

report:
	@mkdir -p results
	@$(PY) -m profiling.nsys_breakdown --stats-csv profiling/raw/kern_sum.csv --out results || true
	@$(PY) -m profiling.ncu_analysis --csv profiling/raw/ncu_fused.csv --out results || true
	@echo "归因模板：profiling/attribution_report.md（数字回填后另存 results/attribution_$(shell date +%Y%m%d).md）"

repro: bench-gemm bench-ops plots report fill
	@echo "repro: DONE —— 检查 results/ 下的 CSV 与 PNG，表格已自动回填到 README"

# ---- 后加的补充目标 ------------------------------------------------------
# 这四个对应 tools/ 下的工具与端到端测量，原先只在命令行里手敲，没有 make 入口。

fill:
	@$(PY) -m tools.fill_tables

e2e:
	@mkdir -p results/e2e_base
	@test -n "$(MODEL)" || (echo "需要 MODEL_PATH=<服务端 /v1/models 里的 id>"; exit 1)
	@$(PY) -m benchmarks.http_bench --model $(MODEL) --concurrency $(BATCHES) \
		--num-prompts 32 --out-len 128 --out results/e2e_base

synth:
	@mkdir -p results/synth
	@$(PY) -m benchmarks.synth_decode --layers 24 --hidden 2048 --kv-len 512 --steps 64

# WSL 下 CUPTI 不报 kernel 活动，只能数 API 层的 cudaLaunchKernel + cuLaunchKernel。
# 两个 API 必须相加：torch 走 Runtime、Triton 走 Driver，只数一个会漏掉另一半。
launch:
	@for op in rmsnorm rope swiglu; do \
	  for impl in baseline fused; do \
	    nsys profile -t cuda --force-overwrite true -o /tmp/l_$${op}_$${impl} \
	      $(PY) -m tools.count_launches --op $$op --impl $$impl --iters 20 >/dev/null 2>&1 || true; \
	    printf "%-10s %-9s " "$$op" "$$impl"; \
	    nsys stats --report cuda_api_sum /tmp/l_$${op}_$${impl}.nsys-rep 2>/dev/null \
	      | awk '/cudaLaunchKernel|cuLaunchKernel/ {s+=$$3} END {if (s) print s; else print "无数据"}'; \
	  done; \
	done
	@echo "除以 25 得到每次调用的 kernel 数，写入 results/launch_counts.csv"

run-all:
	@bash tools/run_all.sh

clean:
	@rm -rf build .pytest_cache
	@find . -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null || true
	@find . -name '*.pyc' -delete 2>/dev/null || true
	@find . -name '*.o' -o -name '*.so' -o -name '*.cubin' | xargs -r rm -f
	@rm -f results/*.tmp results/*.raw
	@echo "clean: OK（results/*.csv 与 *.png 保留）"

distclean: clean
	@rm -f results/*.csv results/*.png results/*.md
	@rm -rf profiling/raw
	@echo "distclean: OK"
