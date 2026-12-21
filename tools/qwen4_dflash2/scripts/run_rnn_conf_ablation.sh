#!/usr/bin/env bash
# ==============================================================================
# 3-Arm Ablation & Confidence Early-Stopping Pareto Benchmark Runner in DeepSpec
# Compares:
#   Arm 1: Standard DFlash2 (`selector_type="standard"`, fixed 7 proposals)
#   Arm 2: DFlash2 + RNNTopKSelector (`--confidence-threshold 0.0`, full 7 proposals
#          + records 1,000-bin per-position ECE / AUROC / Brier & reliability_diagram.png)
#   Arm 3: DFlash2 + RNNTopKSelector + AcceptRatePredictor sweeping dynamic early-stop
#          thresholds (`0.25`, `0.35`, `0.45`, `0.55`) to trace `(accept_len, #propose, verify_rate)`
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

TARGET_MODEL="${TARGET_MODEL:-Qwen/Qwen4-35B-A3B}"
BASELINE_DRAFT="${BASELINE_DRAFT:-RadixArk/Qwen4-35B-A3B-Dflash2}"
RNN_CONF_DRAFT="${RNN_CONF_DRAFT:-${HOME}/checkpoints/deepspec/dflash2_rnn_conf_block8_qwen4_35b_a3b/step_latest/serving_dflash2}"
TEMPERATURE="${TEMPERATURE:-1.0}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"
THRESHOLDS="${THRESHOLDS:-0.0 0.25 0.35 0.45 0.55}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/artifacts/ablation_rnn_conf}"

mkdir -p "${OUT_DIR}/tb"
cd "${REPO_ROOT}"

echo "=== [Arm 1] Evaluating Standard DFlash2 Baseline (${BASELINE_DRAFT}) ==="
python3 eval.py \
  --target_name_or_path "${TARGET_MODEL}" \
  --draft_name_or_path "${BASELINE_DRAFT}" \
  --temperature "${TEMPERATURE}" \
  --max-new-tokens "${MAX_NEW_TOKENS}" \
  --enable-thinking \
  | tee "${OUT_DIR}/arm1_standard_dflash2_T${TEMPERATURE}.log"

for TAU in ${THRESHOLDS}; do
  TAG="${TAU//./p}"
  echo "=== [Arm 2/3] Evaluating DFlash2-RNN-Conf (${RNN_CONF_DRAFT}) at confidence_threshold=${TAU} ==="
  TB_ARGS=()
  if [[ "${TAU}" == "0.0" ]]; then
    # Threshold 0.0 collects full 1,000-bin reliability diagrams + ECE/AUROC/Brier without truncating proposals
    TB_ARGS=(--tensorboard-dir "${OUT_DIR}/tb" --step 0)
  fi
  python3 eval.py \
    --target_name_or_path "${TARGET_MODEL}" \
    --draft_name_or_path "${RNN_CONF_DRAFT}" \
    --temperature "${TEMPERATURE}" \
    --max-new-tokens "${MAX_NEW_TOKENS}" \
    --confidence-threshold "${TAU}" \
    --enable-thinking \
    "${TB_ARGS[@]+"${TB_ARGS[@]}"}" \
    | tee "${OUT_DIR}/arm_rnn_conf_tau_${TAG}_T${TEMPERATURE}.log"
done

echo "[DONE] Ablation logs and reliability diagrams written to ${OUT_DIR}"
