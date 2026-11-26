#!/usr/bin/env bash
# =============================================================================
# cuda_gemm/ncu_collect.sh —— 按版本采集 ncu 面板
#
# 文件职责
# --------
# 1. 对指定版本的可执行文件做定向 ncu 采集：只抓目标 kernel、只抓 3 次 launch，
#    避免全量采集把 7B 前向重放几十遍（那是分钟级的时间浪费）
# 2. 输出 --csv 到 profiling/raw/，供 profiling/ncu_analysis.py 解析
# 3. W0 前置校验：先探测硬件计数器权限，遇到 ERR_NVGPUCTRPERM 直接给出三条备选路径
#
# 为什么必须按 kernel 名 + launch 次数双重限制
# -------------------------------------------
# ncu 会对每个匹配的 kernel 做多次重放以收集不同 pass 的计数器。一个 1024^3 的
# naive SGEMM 单次约毫秒级，重放几十次尚可忍受；但若在 vLLM 前向上采集，一次
# 重放就是分钟级，且会触发显存不足。限制范围是采集能落地的前提，不是优化。
#
# TODO
# ----
# [ ] 增加 --set full 选项（用于最终报告的单次精采，日常用分节采集即可）
# [ ] 采集后自动调用 profiling/ncu_analysis.py 生成对比表
# [ ] 支持远端（云单卡）采集：本地只保留解析脚本，避免把 trace 传来传去
#
# 验收标准
# --------
# - 每个版本产出 profiling/raw/ncu_<version>.csv，行数 >= 1（含目标 kernel）
# - 权限不足时脚本 exit 3 并打印三条备选路径，不产生空目录假成功
# - 采集两次同一版本，dram__bytes.sum 的相对偏差 < 1%（说明采集稳定）
# =============================================================================
set -euo pipefail

ARCH="${ARCH:-sm_89}"
SIZES="${SIZES:-1024}"
VERSIONS="${VERSIONS:-v5_thread_tiling_2d,v8_warp_tiling}"
LAUNCH_SKIP="${LAUNCH_SKIP:-25}"   # warmup 20 轮 + 少量余量，跳过冷启动
LAUNCH_COUNT="${LAUNCH_COUNT:-3}"
OUT="${OUT:-profiling/raw}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="$REPO_ROOT/build"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --arch)          ARCH="$2"; shift 2 ;;
    --sizes)         SIZES="$2"; shift 2 ;;
    --versions)      VERSIONS="$2"; shift 2 ;;
    --launch-count)  LAUNCH_COUNT="$2"; shift 2 ;;
    --out)           OUT="$2"; shift 2 ;;
    -h|--help)       sed -n '2,40p' "$0"; exit 0 ;;
    *) echo "未知参数: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$OUT"

if ! command -v ncu >/dev/null 2>&1; then
  echo "[SKIP] 未找到 ncu（Nsight Compute）。安装：apt install nsight-compute-2024.2" >&2
  exit 0
fi

# --- 编译（-lineinfo 已在 benchmark.py 中固定，这里复用其产物或现场编译）---
if [[ ! -d "$BUILD" || -z "$(ls -A "$BUILD" 2>/dev/null || true)" ]]; then
  echo "[info] build/ 为空，先调用 benchmark.py 编译（--dry-run 不做实际测量）"
  ( cd "$REPO_ROOT" && python -m cuda_gemm.benchmark --sizes "$SIZES" --iters 1 \
      --warmup 0 --no-check ) || {
      echo "[FAIL] 编译失败，先修 nvcc/arch 再采集" >&2; exit 1; }
fi

# --- W0 前置阻断项：硬件计数器权限探测 ---
PROBE_EXE="$(ls "$BUILD"/v*.exe "$BUILD"/v* 2>/dev/null | head -n1 || true)"
if [[ -z "$PROBE_EXE" ]]; then
  echo "[FAIL] build/ 下没有可执行文件" >&2
  exit 1
fi

echo "== 探测 ncu 计数器权限 =="
set +e
PROBE_LOG="$OUT/permission_probe.log"
ncu --metrics gpu__time_duration.sum --launch-count 1 \
    "$PROBE_EXE" 256 256 256 --warmup 0 --iters 1 --no-check >"$PROBE_LOG" 2>&1
PROBE_RC=$?
set -e

if grep -q "ERR_NVGPUCTRPERM" "$PROBE_LOG"; then
  cat >&2 <<'EOF'
[BLOCKED] ERR_NVGPUCTRPERM：当前环境不允许访问 GPU 性能计数器。

这是 W0 必须定案的前置阻断项（见 README「边界与反例」）。三条备选路径：
  1) Linux 双系统（推荐）：原生驱动下 sudo ncu 即可，无需额外成本
  2) 云上单卡按小时（~10 卡时预算）：A100/L4 单卡实例，镜像自带 ncu
  3) Windows 原生 ncu（非 WSL2）：需在 NVIDIA 控制面板开启「开发者模式」
WSL2 下即便 sudo 也通常不可用，不要在这条路上耗时间。
EOF
  exit 3
fi
if [[ $PROBE_RC -ne 0 ]]; then
  echo "[WARN] 权限探测返回 $PROBE_RC，继续尝试采集，结果可能不完整。日志：$PROBE_LOG" >&2
fi
echo "== 权限探测通过 =="

# --- 逐版本采集 ---
IFS=',' read -r -a VER_LIST <<< "$VERSIONS"
for V in "${VER_LIST[@]}"; do
  EXE="$BUILD/$V"
  [[ -f "$EXE.exe" ]] && EXE="$EXE.exe"
  if [[ ! -f "$EXE" ]]; then
    echo "[WARN] 缺少 $V 的可执行文件，跳过（先跑 make bench-gemm）" >&2
    continue
  fi
  # kernel 名 = 源文件名去掉版本后缀，例如 sgemm_v8_warp_tiling -> "sgemm_v8"
  KREGEX="sgemm_${V%%_*}"
  CSV="$OUT/ncu_${V}.csv"
  echo "== 采集 $V (kernel~$KREGEX) -> $CSV =="
  ncu --target-processes all \
      --kernel-name "regex:${KREGEX}" \
      --launch-skip "$LAUNCH_SKIP" \
      --launch-count "$LAUNCH_COUNT" \
      --section SpeedOfLight \
      --section MemoryWorkloadAnalysis \
      --section Occupancy \
      --section LaunchStats \
      --section WarpStateStats \
      --csv --page raw \
      "$EXE" "$SIZES" "$SIZES" "$SIZES" \
      --warmup 20 --iters 100 >"$CSV" 2>"$OUT/ncu_${V}.log" || {
        echo "[WARN] $V 采集返回非零，检查 $OUT/ncu_${V}.log" >&2; }
done

echo "== 完成。下一步：python -m profiling.ncu_analysis --csv $OUT/ncu_v8_warp_tiling.csv =="
