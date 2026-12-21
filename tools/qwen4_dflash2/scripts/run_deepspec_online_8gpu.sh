#!/usr/bin/env bash
# ==============================================================================
# Native DeepSpec 8-GPU Zero-Disk Online DFlash2 Training Launcher
#   - GPUs 0,1,2,3 : `tap_server.py` sharding Qwen4-35B-A3B (`DSTAP002` binary BF16 taps)
#   - GPUs 4,5,6,7 : DeepSpec `train.py` (`Qwen3DFlash2Trainer` FSDP + FlexAttention + CE + L1)
#   - Auto-exports : `~/checkpoints/deepspec/<exp_name>/step_latest/serving_dflash2` (81 tensors)
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

STAGE="public"
EXTERNAL_TAP_SERVER=0
TAP_GPUS="${TAP_GPUS:-0,1,2,3}"
TRAIN_GPUS="${TRAIN_GPUS:-4,5,6,7}"
TAP_HOST="${TAP_HOST:-127.0.0.1}"
TAP_PORT="${TAP_PORT:-18100}"
TARGET_TAP_MODEL="${TARGET_TAP_MODEL:-Qwen/Qwen4-35B-A3B}"
EXTRA_OPTS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage)
      STAGE="$2"
      shift 2
      ;;
    --external-tap-server)
      EXTERNAL_TAP_SERVER=1
      shift
      ;;
    --opts)
      EXTRA_OPTS+=(--opts "$2")
      shift 2
      ;;
    *)
      echo "Unknown flag: $1" >&2
      exit 1
      ;;
  esac
done

if [[ "${STAGE}" == "public" ]]; then
  CONFIG_PATH="${REPO_ROOT}/config/dflash2/dflash2_qwen4_35b_a3b_public.py"
  TRAIN_JSONL="${PUBLIC_JSONL:-${REPO_ROOT}/artifacts/datasets/qwen4_public_onpolicy_regen.jsonl}"
  EXP_NAME="dflash2_block8_qwen4_35b_a3b_public"
elif [[ "${STAGE}" == "private" ]]; then
  CONFIG_PATH="${REPO_ROOT}/config/dflash2/dflash2_qwen4_35b_a3b_private.py"
  TRAIN_JSONL="${PRIVATE_BLENDED_JSONL:-${REPO_ROOT}/artifacts/datasets/qwen4_private_85_replay_15.jsonl}"
  EXP_NAME="dflash2_block8_qwen4_35b_a3b_private"
elif [[ "${STAGE}" == "rnn_conf" ]]; then
  CONFIG_PATH="${REPO_ROOT}/config/dflash2/dflash2_rnn_conf_qwen4_35b_a3b.py"
  TRAIN_JSONL="${PUBLIC_JSONL:-${REPO_ROOT}/artifacts/datasets/qwen4_public_onpolicy_regen.jsonl}"
  EXP_NAME="dflash2_rnn_conf_block8_qwen4_35b_a3b"
else
  echo "[ERROR] --stage must be 'public', 'private', or 'rnn_conf' (got '${STAGE}')" >&2
  exit 1
fi

if [[ ! -f "${TRAIN_JSONL}" ]]; then
  echo "[ERROR] Training JSONL not found: ${TRAIN_JSONL}" >&2
  echo "        Run tools/qwen4_dflash2/scripts/prepare_onpolicy_data.py first." >&2
  exit 1
fi

TAP_PID=""
cleanup() {
  if [[ -n "${TAP_PID}" ]]; then
    echo "[CLEANUP] Stopping background DeepSpec tap_server.py (PID=${TAP_PID})..."
    kill "${TAP_PID}" 2>/dev/null || true
    wait "${TAP_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

if [[ "${EXTERNAL_TAP_SERVER}" == "0" ]]; then
  echo "=== [1/3] Launching DeepSpec Qwen4 Tap Server on GPUs ${TAP_GPUS} (${TAP_HOST}:${TAP_PORT}) ==="
  CUDA_VISIBLE_DEVICES="${TAP_GPUS}" python3 "${SCRIPT_DIR}/tap_server.py" \
    --model "${TARGET_TAP_MODEL}" \
    --host "${TAP_HOST}" \
    --port "${TAP_PORT}" &
  TAP_PID=$!
fi

PROTO="http"
HEALTH_URL="${PROTO}://${TAP_HOST}:${TAP_PORT}/health"
echo "[WAIT] Polling tap_server health (${HEALTH_URL})..."
for i in $(seq 1 90); do
  if curl -sf "${HEALTH_URL}" >/dev/null 2>&1; then
    echo "[OK] tap_server healthy."
    break
  fi
  if [[ "${i}" -eq 90 ]]; then
    echo "[ERROR] Timed out waiting for tap_server at ${HEALTH_URL}" >&2
    exit 1
  fi
  sleep 5
done

echo "=== [2/3] Launching 4-GPU FSDP DeepSpec Qwen3DFlash2Trainer on GPUs ${TRAIN_GPUS} (stage=${STAGE}) ==="
cd "${REPO_ROOT}"
CUDA_VISIBLE_DEVICES="${TRAIN_GPUS}" python3 train.py \
  --config "${CONFIG_PATH}" \
  --opts "data.train_jsonl_path=${TRAIN_JSONL}" \
  --opts "data.online_tap_host=${TAP_HOST}" \
  --opts "data.online_tap_port=${TAP_PORT}" \
  "${EXTRA_OPTS[@]+"${EXTRA_OPTS[@]}"}"

SERVING_EXPORT="${HOME}/checkpoints/deepspec/${EXP_NAME}/step_latest/serving_dflash2"
if [[ "${STAGE}" != "rnn_conf" && -d "${SERVING_EXPORT}" ]]; then
  echo "=== [3/3] Verifying exported 81-tensor serving checkpoint (${SERVING_EXPORT}) ==="
  python3 "${SCRIPT_DIR}/verify_taps_and_sanitize.py" sanitize \
    --src-dir "${SERVING_EXPORT}" \
    --dst-dir "${SERVING_EXPORT}" \
    --verify-reload
elif [[ -d "${SERVING_EXPORT}" ]]; then
  echo "=== [3/3] Exported 86-tensor DFlash2-RNN-Conf checkpoint ready at: ${SERVING_EXPORT} ==="
fi

echo "[DONE] DeepSpec online DFlash2 training complete!"
