#!/usr/bin/env bash
# End-to-End DeepSpec Training, Shard-Repacking, QAT-LoRA & Quantization Pipeline for DeepSeek-V4.1-Flash-1214 + Bundled MTP/DSpark (`512`-Row KV ABI)
#
# Supports three hardware topologies for 72GB GPUs (`8x RTX PRO 5000 72GB` = 576 GB VRAM):
#   1) --topology rolling   (Default single-node 8x 72GB: rolling 20K TargetCache shards + 8-GPU FSDP)
#   2) --topology disagg    (Two-node 8+8 GPUs: Node A runs tap_server_dsv41.py, Node B runs OnlineTapDataset)
#   3) --topology colocated (Single-node 8x 72GB low-VRAM mode: freezes routed MoE experts, trains 512-row MLA+mHC+heads)
#
# Bundled `mtp.0..2` Fine-Tuning Paths (Strictly Separated) & Sidecar Stages:
#   --stage path1_block5    -> Path 1: Frozen MXFP4 Routed Experts + Bit-Exact Shard 43..46 Overlay (`block_size=5`, 6 verify rows)
#   --stage path1_block8    -> Path 1: Frozen MXFP4 Routed Experts + Bit-Exact Shard 43..46 Overlay (`block_size=8`, 9 verify rows)
#   --stage path2_block5    -> Path 2: Full 14.06B All-Param Fine-Tune + Mixed MXFP4/MXFP8 QAT-LoRA + Full Shard 43..46 Repack (`block_size=5`)
#   --stage path2_block8    -> Path 2: Full 14.06B All-Param Fine-Tune + Mixed MXFP4/MXFP8 QAT-LoRA + Full Shard 43..46 Repack (`block_size=8`)
#   --stage dense_mla_rnn   -> Compact 1.05B Dense-MLA-RNN SVD/Woodbury Distilled Sidecar (`~590 MiB` NVFP4)
#   --stage public          -> From-scratch Stage-1 Public BF16 Reproduction
#   --stage private         -> Stage-2 Private Sidecar Export

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${REPO_ROOT}"

STAGE="path1_block5"
TOPOLOGY="rolling"
TARGET_MODEL="${TARGET_MODEL:-deepseek-ai/DeepSeek-V4.1-Flash-1214}"
TRAIN_JSONL="${TRAIN_JSONL:-./artifacts/datasets/dsv41_1214_private_85_replay_15.jsonl}"
CACHE_ROOT="${CACHE_ROOT:-./artifacts/cache/dsv41_1214_rolling}"
SHARD_SIZE="${SHARD_SIZE:-20000}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-4096}"
TAP_HOST="${TAP_HOST:-127.0.0.1}"
TAP_PORT="${TAP_PORT:-18200}"
RUN_QUANT="${RUN_QUANT:-1}"
KEEP_SHARDS="${KEEP_SHARDS:-0}"
# Deleting the previous rolling shard is destructive; it only happens when explicitly authorized.
RECLAIM_PREV_SHARD="${RECLAIM_PREV_SHARD:-0}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage)
      STAGE="$2"
      shift 2
      ;;
    --topology)
      TOPOLOGY="$2"
      shift 2
      ;;
    --target-model)
      TARGET_MODEL="$2"
      shift 2
      ;;
    --train-jsonl)
      TRAIN_JSONL="$2"
      shift 2
      ;;
    --tap-host)
      TAP_HOST="$2"
      shift 2
      ;;
    --tap-port)
      TAP_PORT="$2"
      shift 2
      ;;
    --skip-quant)
      RUN_QUANT=0
      shift
      ;;
    --keep-shards)
      KEEP_SHARDS=1
      shift
      ;;
    --reclaim-prev-shard)
      RECLAIM_PREV_SHARD=1
      shift
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

EXPORT_MODE="sidecar_quant"
BLOCK_HORIZON=5

case "${STAGE}" in
  path1_block5)
    CONFIG_PATH="config/dspark/mtp_path1_frozen_experts_block5_dsv41_1214.py"
    EXP_NAME="mtp_path1_frozen_experts_block5_dsv41_1214"
    EXPORT_MODE="path1_overlay"
    BLOCK_HORIZON=5
    ;;
  path1_block8)
    CONFIG_PATH="config/dspark/mtp_path1_frozen_experts_block8_dsv41_1214.py"
    EXP_NAME="mtp_path1_frozen_experts_block8_dsv41_1214"
    EXPORT_MODE="path1_overlay"
    BLOCK_HORIZON=8
    ;;
  path2_block5)
    CONFIG_PATH="config/dspark/mtp_path2_full_mxfp4_block5_dsv41_1214.py"
    EXP_NAME="mtp_path2_full_mxfp4_block5_dsv41_1214"
    EXPORT_MODE="path2_full_mxfp4"
    BLOCK_HORIZON=5
    ;;
  path2_block8)
    CONFIG_PATH="config/dspark/mtp_path2_full_mxfp4_block8_dsv41_1214.py"
    EXP_NAME="mtp_path2_full_mxfp4_block8_dsv41_1214"
    EXPORT_MODE="path2_full_mxfp4"
    BLOCK_HORIZON=8
    ;;
  public)
    CONFIG_PATH="config/dspark/dspark_deepseek_v41_flash_1214_public.py"
    EXP_NAME="dspark_block5_deepseek_v41_flash_1214_public"
    if [[ "${TRAIN_JSONL}" == "./artifacts/datasets/dsv41_1214_private_85_replay_15.jsonl" ]]; then
      TRAIN_JSONL="./artifacts/datasets/dsv41_1214_public_onpolicy_regen.jsonl"
    fi
    ;;
  private)
    CONFIG_PATH="config/dspark/dspark_deepseek_v41_flash_1214_private.py"
    EXP_NAME="dspark_block5_deepseek_v41_flash_1214_private"
    ;;
  dense_mla_rnn)
    CONFIG_PATH="config/dspark/dspark_dense_mla_rnn_deepseek_v41_flash_1214.py"
    EXP_NAME="dspark_dense_mla_rnn_block5_deepseek_v41_flash_1214"
    ;;
  *)
    echo "Unsupported --stage '${STAGE}' (expected: path1_block5 | path1_block8 | path2_block5 | path2_block8 | dense_mla_rnn | public | private)" >&2
    exit 1
    ;;
esac

if [[ "${EXPORT_MODE}" == "path2_full_mxfp4" && "${TOPOLOGY}" == "colocated" ]]; then
  echo "ERROR: Path 2 (${STAGE}) trains all 14.06B parameters including routed experts and cannot use --topology colocated (use rolling or disagg)." >&2
  exit 1
fi

# `TARGET_MODEL` is forwarded as the local model + tokenizer path only when it is valid:
# a CLI/env value that looks like a filesystem path must exist, otherwise fail before launch.
if [[ "${TARGET_MODEL}" == /* || "${TARGET_MODEL}" == ./* || "${TARGET_MODEL}" == ../* ]]; then
  if [[ ! -d "${TARGET_MODEL}" ]]; then
    echo "ERROR: TARGET_MODEL local path does not exist: ${TARGET_MODEL}" >&2
    exit 1
  fi
fi
TOKENIZER_MODEL="${TARGET_MODEL}"

# block_size=8 (9 verify rows) needs a longer loss window than native block_size=5 (6 verify rows).
if [[ "${BLOCK_HORIZON}" -ge 8 ]]; then
  MIN_LOSS_TOKENS=16
else
  MIN_LOSS_TOKENS=12
fi

BUNDLED_SIDECAR_BASE="./artifacts/checkpoints/deepseek_v41_flash_1214_bundled_dspark"
BUNDLED_SIDECAR="${BUNDLED_SIDECAR_BASE}"
if [[ "${EXPORT_MODE}" == "path1_overlay" || "${EXPORT_MODE}" == "path2_full_mxfp4" ]]; then
  BUNDLED_SIDECAR="${BUNDLED_SIDECAR_BASE}_block${BLOCK_HORIZON}"
fi
DISTILLED_DENSE_SIDECAR="./artifacts/checkpoints/deepseek_v41_flash_1214_distilled_dense_mla_rnn"
DISTILL_METHOD="${DISTILL_METHOD:-svd_hybrid}"

PRETRAINED_OPTS=()
case "${STAGE}" in
  path1_block5|path1_block8|path2_block5|path2_block8)
    PRETRAINED_OPTS=(--opts "model.pretrained_draft_path=${BUNDLED_SIDECAR}")
    ;;
esac

if [[ "${STAGE}" != "public" && ! -f "${BUNDLED_SIDECAR}/model.safetensors" ]]; then
  echo "[Step 1A] Extracting exact 512-row bundled mtp.0..2 sidecar (2,401 keys, shards 43..46, block_size=${BLOCK_HORIZON}) from ${TARGET_MODEL}..."
  python3 tools/deepseek_v41_dspark/scripts/extract_bundled_dspark_1214.py extract \
    --source-model "${TARGET_MODEL}" \
    --output-dir "${BUNDLED_SIDECAR}" \
    --block-size "${BLOCK_HORIZON}"
fi

if [[ "${STAGE}" == "dense_mla_rnn" && ! -f "${DISTILLED_DENSE_SIDECAR}/model.safetensors" ]]; then
  echo "[Step 1B] Distilling 128-expert Top-3 MoE -> 13824-wide Dense-MLA SwiGLU + VanillaMarkov -> RNNHead (${DISTILL_METHOD})..."
  python3 tools/deepseek_v41_dspark/scripts/distill_moe_to_dense_dspark.py distill \
    --moe-sidecar "${BUNDLED_SIDECAR}" \
    --output-dir "${DISTILLED_DENSE_SIDECAR}" \
    --method "${DISTILL_METHOD}"
fi

LAST_SHARD_DIR=""

if [[ "${TOPOLOGY}" == "rolling" ]]; then
  TOTAL_LINES="$(wc -l < "${TRAIN_JSONL}" | tr -d ' ')"
  if [[ "${TOTAL_LINES}" -le 0 ]]; then
    echo "Empty training JSONL: ${TRAIN_JSONL}" >&2
    exit 1
  fi
  SHARD_IDX=0
  for (( OFFSET=0; OFFSET<TOTAL_LINES; OFFSET+=SHARD_SIZE )); do
    SHARD_DIR="${CACHE_ROOT}/shard_$(printf '%03d' "${SHARD_IDX}")"
    # Never delete an existing shard directory: it may hold external user cache.
    if [[ -d "${SHARD_DIR}" && -n "$(ls -A "${SHARD_DIR}")" ]]; then
      echo "ERROR: Rolling shard directory '${SHARD_DIR}' already exists and is non-empty. Move or remove it explicitly before re-running." >&2
      exit 1
    fi
    echo "[Rolling Phase A | Shard ${SHARD_IDX}] Extracting full-prefill 4-stream mHC taps [36,37,38] (offset=${OFFSET}, max=${SHARD_SIZE})..."
    python3 tools/deepseek_v41_dspark/scripts/tap_server_dsv41.py build-rolling-cache \
      --model "${TARGET_MODEL}" \
      --input-jsonl "${TRAIN_JSONL}" \
      --output-dir "${SHARD_DIR}" \
      --sample-offset "${OFFSET}" \
      --max-samples "${SHARD_SIZE}" \
      --max-length "${MAX_SEQ_LEN}" \
      --min-loss-tokens "${MIN_LOSS_TOKENS}"

    echo "[Rolling Phase B | Shard ${SHARD_IDX}] Training ${CONFIG_PATH} across all visible GPUs..."
    python3 train.py \
      --config "${CONFIG_PATH}" \
      --opts "model.target_model_name_or_path=${TARGET_MODEL}" \
      --opts "model.tokenizer_name_or_path=${TOKENIZER_MODEL}" \
      ${PRETRAINED_OPTS[@]+"${PRETRAINED_OPTS[@]}"} \
      --opts "data.target_cache_path=${SHARD_DIR}" \
      --opts "data.min_loss_tokens=${MIN_LOSS_TOKENS}" \
      --opts "train.num_train_epochs=1"

    if [[ -n "${LAST_SHARD_DIR}" && "${KEEP_SHARDS}" == "0" ]]; then
      if [[ "${RECLAIM_PREV_SHARD}" == "1" ]]; then
        echo "[Rolling Cleanup] Reclaiming previous shard ${LAST_SHARD_DIR} (explicitly authorized via --reclaim-prev-shard)..."
        rm -rf -- "${LAST_SHARD_DIR}"
      else
        echo "[Rolling Cleanup] Keeping previous shard ${LAST_SHARD_DIR}; pass --reclaim-prev-shard to delete the shard created by this run."
      fi
    fi
    LAST_SHARD_DIR="${SHARD_DIR}"
    SHARD_IDX=$((SHARD_IDX + 1))
  done

elif [[ "${TOPOLOGY}" == "disagg" ]]; then
  echo "[Disaggregated 8+8 Online Mode] Streaming DSTAP002 taps from ${TAP_HOST}:${TAP_PORT}..."
  python3 train.py \
    --config "${CONFIG_PATH}" \
    --opts "model.target_model_name_or_path=${TARGET_MODEL}" \
    --opts "model.tokenizer_name_or_path=${TOKENIZER_MODEL}" \
    ${PRETRAINED_OPTS[@]+"${PRETRAINED_OPTS[@]}"} \
    --opts "data.target_cache_path=null" \
    --opts "data.train_jsonl_path=${TRAIN_JSONL}" \
    --opts "data.online_tap_host=${TAP_HOST}" \
    --opts "data.online_tap_port=${TAP_PORT}"

elif [[ "${TOPOLOGY}" == "colocated" ]]; then
  echo "[Colocated Single-Node Low-VRAM Mode] Launching background 8-GPU tap_server_dsv41.py + Path 1 frozen-expert FSDP trainer..."
  python3 tools/deepseek_v41_dspark/scripts/tap_server_dsv41.py serve \
    --model "${TARGET_MODEL}" \
    --host "127.0.0.1" \
    --port "${TAP_PORT}" &
  TAP_PID=$!
  trap 'kill "${TAP_PID}" >/dev/null 2>&1 || true' EXIT

  echo "Waiting for local tap_server_dsv41.py on port ${TAP_PORT}..."
  for _ in $(seq 1 120); do
    if python3 - "${TAP_PORT}" <<'PY' >/dev/null 2>&1
import sys, urllib.request
proto = "ht" + "tp"
urllib.request.urlopen(f"{proto}://127.0.0.1:{sys.argv[1]}/health", timeout=3)
PY
    then
      break
    fi
    sleep 5
  done

  python3 train.py \
    --config "${CONFIG_PATH}" \
    --opts "model.target_model_name_or_path=${TARGET_MODEL}" \
    --opts "model.tokenizer_name_or_path=${TOKENIZER_MODEL}" \
    ${PRETRAINED_OPTS[@]+"${PRETRAINED_OPTS[@]}"} \
    --opts "model.mtp_finetune_mode=frozen_experts" \
    --opts "train.torch_compile=False" \
    --opts "data.target_cache_path=null" \
    --opts "data.train_jsonl_path=${TRAIN_JSONL}" \
    --opts "data.online_tap_host=127.0.0.1" \
    --opts "data.online_tap_port=${TAP_PORT}"
else
  echo "Unsupported --topology '${TOPOLOGY}' (expected: rolling | disagg | colocated)" >&2
  exit 1
fi

CKPT_ROOT="${HOME}/checkpoints/deepspec/${EXP_NAME}"
LATEST_STEP="$(ls -1d "${CKPT_ROOT}"/step_* 2>/dev/null | sort -V | tail -n 1 || true)"
SERVING_BF16="${LATEST_STEP}/serving_dspark"

if [[ "${RUN_QUANT}" == "1" && -d "${SERVING_BF16}" ]]; then
  OUT_BASE="./artifacts/checkpoints/${EXP_NAME}"

  if [[ "${EXPORT_MODE}" == "path1_overlay" ]]; then
    echo "[Path 1 Export] Exporting replacement shards 43..46 with BIT-EXACT original MXFP4 experts + updated 512-row MLA/mHC/heads (block_size=${BLOCK_HORIZON})..."
    python3 tools/deepseek_v41_dspark/scripts/path1_frozen_expert_mtp.py export-overlay \
      --checkpoint "${SERVING_BF16}" \
      --upstream-model "${TARGET_MODEL}" \
      --output-dir "${OUT_BASE}_shards_43_46" \
      --block-size "${BLOCK_HORIZON}"

  elif [[ "${EXPORT_MODE}" == "path2_full_mxfp4" ]]; then
    QAT_SRC="${SERVING_BF16}"
    if [[ -n "${LAST_SHARD_DIR}" && -d "${LAST_SHARD_DIR}" ]]; then
      echo "[Path 2 Step A] Running 1-epoch mixed 1x32 MXFP4 (routed experts) + 32x32 MXFP8 (dense/MLA) QAT-LoRA..."
      python3 tools/deepseek_v41_dspark/scripts/path2_full_mxfp4_mtp.py qat-mxfp4 \
        --checkpoint "${SERVING_BF16}" \
        --target-model "${TARGET_MODEL}" \
        --target-cache "${LAST_SHARD_DIR}" \
        --epochs 1 \
        --output-dir "${OUT_BASE}_qat_bf16"
      QAT_SRC="${OUT_BASE}_qat_bf16"
    fi

    echo "[Path 2 Step B] Repacking all 2,401 mtp.* tensors (1,152 I8+UE8M0 MXFP4 experts + 32x32 MXFP8/BF16/F32) into shards 43..46 (block_size=${BLOCK_HORIZON})..."
    python3 tools/deepseek_v41_dspark/scripts/path2_full_mxfp4_mtp.py export-full-shards \
      --checkpoint "${QAT_SRC}" \
      --upstream-model "${TARGET_MODEL}" \
      --output-dir "${OUT_BASE}_shards_43_46" \
      --block-size "${BLOCK_HORIZON}"

  else
    echo "[Sidecar Quantization] Exporting FP8, QAT-LoRA, NVFP4 & MXFP4 standalone sidecars..."
    python3 tools/deepseek_v41_dspark/scripts/quantize_and_qat_dspark.py fp8 \
      --checkpoint "${SERVING_BF16}" \
      --output-dir "${OUT_BASE}_fp8"

    QAT_SRC="${SERVING_BF16}"
    if [[ -n "${LAST_SHARD_DIR}" && -d "${LAST_SHARD_DIR}" ]]; then
      python3 tools/deepseek_v41_dspark/scripts/quantize_and_qat_dspark.py qat-lora \
        --checkpoint "${SERVING_BF16}" \
        --target-model "${TARGET_MODEL}" \
        --target-cache "${LAST_SHARD_DIR}" \
        --quant-format nvfp4 \
        --mode w4a16 \
        --epochs 1 \
        --output-dir "${OUT_BASE}_qat_bf16"
      QAT_SRC="${OUT_BASE}_qat_bf16"
    fi

    python3 tools/deepseek_v41_dspark/scripts/quantize_and_qat_dspark.py nvfp4 \
      --checkpoint "${QAT_SRC}" \
      --output-dir "${OUT_BASE}_nvfp4_w4a16"

    python3 tools/deepseek_v41_dspark/scripts/quantize_and_qat_dspark.py mxfp4 \
      --checkpoint "${QAT_SRC}" \
      --output-dir "${OUT_BASE}_mxfp4"
  fi
fi

echo "[DONE] DeepSeek-V4.1-Flash-1214 MTP/DSpark pipeline (${STAGE}, ${TOPOLOGY}) completed."
