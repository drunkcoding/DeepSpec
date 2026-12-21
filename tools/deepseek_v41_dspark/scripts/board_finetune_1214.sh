#!/usr/bin/env bash
# Standalone path1/path2 launcher for DeepSeek-V4.1-Flash-1214 native block8 (8 GPUs, offline, no retries).
set -euo pipefail
umask 077

[[ $# -eq 1 ]] || { echo "usage: $0 path1|path2" >&2; exit 2; }
MODE="$1"
case "$MODE" in
  path1) EXP="mtp_path1_frozen_experts_block8_dsv41_1214" ;;
  path2) EXP="mtp_path2_full_mxfp4_block8_dsv41_1214" ;;
  *) echo "ERROR: expected exactly 'path1' or 'path2', got '$MODE'" >&2; exit 2 ;;
esac
CFG="config/dspark/${EXP}.py"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

MODEL="/data1/models/deepseek-v4.1-flash-1214"
LOG="/output/run.log"
[[ "${HOME:-}" == "/output" ]] || { echo "ERROR: HOME must be /output" >&2; exit 1; }
[[ -d "$MODEL" && -f "$MODEL/model.safetensors.index.json" ]] || { echo "ERROR: model missing at $MODEL" >&2; exit 1; }
[[ -d /output && -w /output && -f /dataset/requests.jsonl && -f "$CFG" ]] || { echo "ERROR: missing /output, /dataset/requests.jsonl, or $CFG" >&2; exit 1; }

CKPT_ROOT="$HOME/checkpoints/deepspec/$EXP"
TB_ROOT="$HOME/tensorboard/deepspec/$EXP"
STEP20="$CKPT_ROOT/step_20"
SERVING="$STEP20/serving_dspark"
for p in "$LOG" /output/sidecar /output/cache /output/export /output/qat_bf16 "$CKPT_ROOT" "$TB_ROOT" /output/request.pt /output/current.pt; do
  [[ ! -e "$p" ]] || { echo "ERROR: stale prior artifact exists: $p (no retries)" >&2; exit 1; }
done

exec > >(tee -a "$LOG") 2>&1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
echo "[board] mode=$MODE config=$CFG model=$MODEL (local-only; no online mode, no upstream mutations)"

python3 -c 'import torch; n = torch.cuda.device_count(); assert n == 8, f"need exactly 8 GPUs, found {n}"; print(f"[ok] visible GPUs={n}")'
AVAIL_KIB="$(df -Pk /output | awk 'NR==2 {print $4}')"
if [[ "$MODE" == "path2" ]]; then MIN_FREE_GIB=600; else MIN_FREE_GIB=300; fi
[[ "$AVAIL_KIB" =~ ^[0-9]+$ ]] && (( AVAIL_KIB > MIN_FREE_GIB * 1024 * 1024 )) || { echo "ERROR: /output free ${AVAIL_KIB:-?} KiB is not > ${MIN_FREE_GIB} GiB (mode=$MODE)" >&2; exit 1; }

echo "[1/4] extract block8 sidecar"
python3 tools/deepseek_v41_dspark/scripts/extract_bundled_dspark_1214.py extract \
  --source-model "$MODEL" --block-size 8 --output-dir /output/sidecar
python3 -c 'import json; a=json.load(open("/output/sidecar/extraction_audit.json")); want={"total_mtp_index_keys":2401,"extracted_tensors":1224,"wkv_rows":512,"dspark_block_size":8}; assert all(a.get(k)==v for k,v in want.items()), a; print("[ok] extraction audit", want)'

echo "[2/4] build native cache (160 samples, layers 36/37/38)"
python3 tools/deepseek_v41_dspark/scripts/native_cache_1214.py \
  --requests /dataset/requests.jsonl --count 160 --model "$MODEL" --output-dir /output/cache
python3 -c 'import json; m=json.load(open("/output/cache/manifest.json")); assert int(m["num_samples"])==160, m; assert [int(x) for x in m["target_layer_ids"]]==[36,37,38], m; print("[ok] cache manifest num_samples=160 target_layer_ids=36,37,38")'

echo "[3/4] train $EXP (8 GPUs, 20 steps, 1 epoch)"
python3 train.py --config "$CFG" \
  --opts "model.target_model_name_or_path=$MODEL" --opts "model.tokenizer_name_or_path=$MODEL" \
  --opts "model.pretrained_draft_path=/output/sidecar" --opts "data.target_cache_path=/output/cache" \
  --opts "data.train_jsonl_path=null" --opts "train.global_batch_size=8" --opts "train.local_batch_size=1" \
  --opts "train.max_train_steps=20" --opts "train.num_train_epochs=1" --opts "logging.checkpointing_steps=10" \
  --opts "logging.logging_steps=1" --opts "model.num_anchors=16" --opts "train.torch_compile=false"

[[ -d "$STEP20" && -f "$SERVING/model.safetensors" && -f "$SERVING/config.json" ]] || { echo "ERROR: missing step_20/serving_dspark at $STEP20" >&2; exit 1; }
for rank in 0 1 2 3 4 5 6 7; do
  [[ -f "$STEP20/training_state.rank${rank}.pt" ]] || { echo "ERROR: missing $STEP20/training_state.rank${rank}.pt" >&2; exit 1; }
done
echo "[ok] step_20 + training_state.rank0..7.pt + serving_dspark present"

echo "[4/4] export ($MODE) -> /output/export"
if [[ "$MODE" == "path1" ]]; then
  python3 tools/deepseek_v41_dspark/scripts/path1_frozen_expert_mtp.py export-overlay \
    --checkpoint "$SERVING" --upstream-model "$MODEL" --output-dir /output/export --block-size 8
else
  python3 tools/deepseek_v41_dspark/scripts/path2_full_mxfp4_mtp.py qat-mxfp4 \
    --checkpoint "$SERVING" --target-model "$MODEL" --target-cache /output/cache \
    --epochs 1 --anchors-per-seq 4 --max-samples 160 --grad-accum 1 --output-dir /output/qat_bf16
  # Explicit Path 2 sample-count audit: 160 samples, 1 epoch, grad-accum=1 => 160 optimizer steps.
  grep -Fq "[Epoch 1/1 | Step 160/160]" "$LOG" || { echo "ERROR: Path 2 QAT processed fewer than 160 samples (missing Step 160/160)" >&2; exit 1; }
  echo "[ok] Path 2 QAT sample-count audit: 160/160"
  python3 tools/deepseek_v41_dspark/scripts/path2_full_mxfp4_mtp.py export-full-shards \
    --checkpoint /output/qat_bf16 --upstream-model "$MODEL" --output-dir /output/export --block-size 8
fi

python3 - "$MODE" <<'PY'
import json, pathlib, sys
mode = sys.argv[1]
out = pathlib.Path("/output/export")
cfg = json.loads((out / "config.json").read_text())
vals = []
for holder in (cfg, cfg.get("text_config") or {}):
    if isinstance(holder, dict) and "dspark_block_size" in holder:
        vals.append(int(holder["dspark_block_size"]))
    if isinstance(holder, dict) and isinstance(holder.get("dspark"), dict) and "block_size" in holder["dspark"]:
        vals.append(int(holder["dspark"]["block_size"]))
assert vals and all(v == 8 for v in vals), f"dspark_block_size != 8: {vals}"
idx = json.loads((out / "model.safetensors.index.json").read_text())
wm = idx.get("weight_map")
assert isinstance(wm, dict) and wm, "missing/empty weight_map"
prefixes = ("mtp.", "model.mtp.", "dspark.", "model.dspark.")
n_mtp = sum(1 for k in wm if k.startswith(prefixes))
assert n_mtp == 2401, f"export index MTP key count {n_mtp} != 2401"
missing = [f for f in set(wm.values()) if not (out / f).exists()]
assert not missing, f"export index references missing shards: {missing[:4]}"
audit_name = "path1_overlay_audit.json" if mode == "path1" else "path2_full_repack_audit.json"
audit = json.loads((out / audit_name).read_text())
assert int(audit["dspark_block_size"]) == 8, f"{audit_name}: {audit.get('dspark_block_size')}"
print(f"[ok] export index keys=2401, {audit_name} dspark_block_size=8, config dspark_block_size=8")
PY
echo "[DONE] $MODE complete -> /output/export (no retries)"
