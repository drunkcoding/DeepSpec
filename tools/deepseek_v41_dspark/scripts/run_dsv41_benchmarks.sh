#!/usr/bin/env bash
# Native DeepSpec Acceptance Evaluation, SM120 Prefix Scheduler Calibration & SGLang Throughput Suite
# Target: DeepSeek-V4.1-Flash-1214 + 3-Stage DSpark (BF16 / FP8 / NVFP4 / MXFP4 / Dense-MLA-RNN)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${REPO_ROOT}"

TARGET_MODEL="${TARGET_MODEL:-deepseek-ai/DeepSeek-V4.1-Flash-1214}"
DRAFT_CKPT="${1:-./artifacts/checkpoints/deepseek_v41_flash_1214_bundled_dspark}"
DRAFT_ARCH="${DRAFT_ARCH:-moe}"
TB_DIR="${TB_DIR:-${HOME}/tensorboard/deepspec/dsv41_1214_eval}"
EVAL_STEP="${EVAL_STEP:-1000}"
SGLANG_HOST="${SGLANG_HOST:-127.0.0.1}"
SGLANG_PORT="${SGLANG_PORT:-30000}"
RUN_SERVING_BENCH="${RUN_SERVING_BENCH:-0}"

echo "================================================================================"
echo "[1/3] Running DeepSpec Native Acceptance & ConfidenceHead Reliability Evaluation"
echo "      Target : ${TARGET_MODEL}"
echo "      Draft  : ${DRAFT_CKPT} (temperature=1.0, enable_thinking=True)"
echo "================================================================================"
python3 eval.py \
  --target_name_or_path "${TARGET_MODEL}" \
  --draft_name_or_path "${DRAFT_CKPT}" \
  --temperature 1.0 \
  --enable-thinking \
  --confidence-threshold 0.0 \
  --tensorboard-dir "${TB_DIR}" \
  --step "${EVAL_STEP}"

ARTIFACT_DIR="${TB_DIR}/artifacts/step_${EVAL_STEP}"
METRICS_FILES=()
if [[ -d "${ARTIFACT_DIR}" ]]; then
  while IFS= read -r mf; do
    METRICS_FILES+=("${mf}")
  done < <(find "${ARTIFACT_DIR}" -name "metrics.json" | sort)
fi

SCHED_OUT="./artifacts/checkpoints/dsv41_1214_${DRAFT_ARCH}_prefix_scheduler_sm120.json"
if [[ "${#METRICS_FILES[@]}" -gt 0 ]]; then
  echo "================================================================================"
  echo "[2/3] Solving Hardware-Aware SM120 DP8+EP8 Prefix Scheduler Thresholds tau*(B)"
  echo "================================================================================"
  python3 tools/deepseek_v41_dspark/scripts/calibrate_prefix_scheduler.py calibrate \
    --metrics-json "${METRICS_FILES[@]}" \
    --draft-arch "${DRAFT_ARCH}" \
    --verify-mode compact \
    --output-json "${SCHED_OUT}"
else
  echo "[2/3] Skipping STS calibration (no ConfidenceHead metrics.json found under ${ARTIFACT_DIR})."
fi

if [[ "${RUN_SERVING_BENCH}" == "1" ]]; then
  echo "================================================================================"
  echo "[3/3] Benchmarking Live SGLang DSPARK Throughput Across Concurrency B=1..512"
  echo "      Note: Use TP8+EP8 for low batch (B<=128) and DP8+EP8 for high batch (B>=224)"
  echo "================================================================================"
  for CONC in 1 8 32 128 256 512; do
    python3 tools/qwen4_dflash2/scripts/benchmark_openai_server.py \
      --host "${SGLANG_HOST}" \
      --port "${SGLANG_PORT}" \
      --model "${TARGET_MODEL}" \
      --concurrency "${CONC}" \
      --num-prompts $(( CONC * 4 )) \
      --max-tokens 1024 \
      --output-json "./artifacts/benchmarks/dsv41_1214_${DRAFT_ARCH}_B${CONC}.json"
  done
else
  cat <<EOF
================================================================================
[3/3] Live Serving Launch Reference (8x RTX PRO 5000 72GB + 188.8 GiB CPU Engram):

  # A. Low-Latency Regime (B <= 128 -> TP8 + EP8):
  python3 -m sglang.launch_server \\
    --model-path "${TARGET_MODEL}" \\
    --speculative-algorithm DSPARK \\
    --speculative-draft-model-path "${DRAFT_CKPT}" \\
    --speculative-num-draft-tokens 5 \\
    --tp-size 8 --ep-size 8 \\
    --engram-config '{"placement": "cpu"}' \\
    --port "${SGLANG_PORT}" --trust-remote-code

  # B. High-Throughput SLA Regime (B >= 224..512 -> DP8 + EP8 + calibrated STS):
  python3 -m sglang.launch_server \\
    --model-path "${TARGET_MODEL}" \\
    --speculative-algorithm DSPARK \\
    --speculative-draft-model-path "${DRAFT_CKPT}" \\
    --speculative-num-draft-tokens 5 \\
    --tp-size 8 --dp-size 8 --enable-dp-attention --ep-size 8 \\
    --engram-config '{"placement": "cpu"}' \\
    --port "${SGLANG_PORT}" --trust-remote-code

  # C. vLLM >= 0.35.0 Reference (requires --block-size=64 BLHNC layout):
  vllm serve "${TARGET_MODEL}" \\
    --tensor-parallel-size 8 --enable-expert-parallel \\
    --block-size 64 \\
    --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \\
    --speculative-config '{"method":"dspark","model":"${DRAFT_CKPT}","num_speculative_tokens":5}'
================================================================================
EOF
fi
