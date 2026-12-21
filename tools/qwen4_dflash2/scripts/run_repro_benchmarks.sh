#!/usr/bin/env bash
# ==============================================================================
# Standalone DeepSpec SGLang Reproduction & Zero-AL Smoke Gate Suite
# Uses `benchmark_openai_server.py` + `DeepSpec/eval_datasets/*.jsonl` (no external `dflash` CLI needed)
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

DRAFTER_PATH="${1:-RadixArk/Qwen4-35B-A3B-Dflash2}"
DRAFTER_QUANT="${DRAFTER_QUANT:-}"
TARGET_MODEL="${TARGET_MODEL:-RadixArk/Qwen4-35B-A3B-NVFP4}"
TP_SIZE="${TP_SIZE:-2}"
SERVER_HOST="${SERVER_HOST:-127.0.0.1}"
SERVER_PORT="${SERVER_PORT:-30000}"
CONCURRENCY="${CONCURRENCY:-64}"
OUT_LOG_DIR="${OUT_LOG_DIR:-${REPO_ROOT}/artifacts/bench_results/$(basename "${DRAFTER_PATH}")}"

mkdir -p "${OUT_LOG_DIR}"
QUANT_ARGS=()
if [[ -n "${DRAFTER_QUANT}" ]]; then
  QUANT_ARGS+=(--speculative-draft-model-quantization "${DRAFTER_QUANT}")
fi

echo "=== Launching SGLang Verification Server (draft=${DRAFTER_PATH}, quant=${DRAFTER_QUANT:-bf16/auto}) ==="
python3 -m sglang.launch_server \
  --model-path "${TARGET_MODEL}" \
  --trust-remote-code \
  --tp-size "${TP_SIZE}" \
  --host "${SERVER_HOST}" \
  --port "${SERVER_PORT}" \
  --mem-fraction-static 0.78 \
  --disable-radix-cache \
  --max-running-requests "${CONCURRENCY}" \
  --context-length 40960 \
  --random-seed 42 \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path "${DRAFTER_PATH}" \
  --speculative-num-draft-tokens 8 \
  --speculative-draft-kv-cache-dtype bf16 \
  --speculative-use-block-verification \
  "${QUANT_ARGS[@]+"${QUANT_ARGS[@]}"}" \
  >"${OUT_LOG_DIR}/sglang_server.log" 2>&1 &
SRV_PID=$!

cleanup() {
  kill "${SRV_PID}" 2>/dev/null || true
}
trap cleanup EXIT

PROTO="http"
HEALTH_URL="${PROTO}://${SERVER_HOST}:${SERVER_PORT}/health"
for i in $(seq 1 90); do
  if curl -sf "${HEALTH_URL}" >/dev/null 2>&1; then
    echo "[OK] SGLang server ready."
    break
  fi
  if [[ "${i}" -eq 90 ]]; then
    echo "[ERROR] Server failed to start; see ${OUT_LOG_DIR}/sglang_server.log" >&2
    exit 1
  fi
  sleep 5
done

echo "=== Running 10-Prompt Greedy Smoke Gate (sglang#39087 zero-AL guard) ==="
python3 "${SCRIPT_DIR}/benchmark_openai_server.py" \
  --host "${SERVER_HOST}" \
  --port "${SERVER_PORT}" \
  --model "${TARGET_MODEL}" \
  --dataset gsm8k \
  --num-prompts 10 \
  --concurrency 2 \
  --temperature 0.0 \
  --min-al 2.5 \
  | tee "${OUT_LOG_DIR}/smoke_10_greedy.json"

for MODE in "sampled" "greedy"; do
  TEMP="1.0"
  if [[ "${MODE}" == "greedy" ]]; then
    TEMP="0.0"
  fi
  for DS in gsm8k math500 aime25 humaneval mbpp mt-bench; do
    echo "=== Evaluating dataset=${DS} mode=${MODE} ==="
    python3 "${SCRIPT_DIR}/benchmark_openai_server.py" \
      --host "${SERVER_HOST}" \
      --port "${SERVER_PORT}" \
      --model "${TARGET_MODEL}" \
      --dataset "${DS}" \
      --concurrency "${CONCURRENCY}" \
      --temperature "${TEMP}" \
      | tee "${OUT_LOG_DIR}/${DS}_${MODE}.json"
  done
done

echo "[DONE] Benchmark summaries written to ${OUT_LOG_DIR}"
