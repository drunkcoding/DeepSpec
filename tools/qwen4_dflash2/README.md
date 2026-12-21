# DeepSpec Native DFlash2 Suite for Qwen4-35B-A3B (`BF16` → `FP8` → `QAT-LoRA` → `NVFP4`)

Self-contained inside `DeepSpec` (zero dependency on the standalone `dflash` repository). Combines `DeepSpec`'s FSDP + `BF16Optimizer` + compiled 512-anchor `FlexAttention` + exact rejection-sampling $L_1$ / `tau_probabilistic` engine with `DFlash2`'s block-isolated 2-tap `GroupedDynamicCausalConv`, rank-256 Top-16 `CandidateSelector` (plus optional `RNNTopKSelector` and `AcceptRatePredictor` confidence head), zero-disk online hidden-state tap streaming, and 81-tensor SGLang/vLLM export.

## Components Added to `DeepSpec`

- **Core Modeling (`deepspec/modeling/dflash2/`)**:
  - `conv.py`: Block-isolated 2-tap `GroupedDynamicCausalConv` (`[B * num_anchors, 8, H]` reshape prevents cross-block tap leakage; identity/zero no-op initialization).
  - `selector.py`: Standard `CandidateSelector` (`successor_codebook` zero-initialized) + optional `RNNTopKSelector` (`DeepSpec` GRU prefix memory fused with Top-16 scoring).
  - `loss.py`: Exponentially decayed unary CE ($\gamma = 4.0$) + exact rejection-sampling $L_1$ (`l1_loss_alpha=0.15`) + live `tau_probabilistic` + strict Top-16 selector CE with `0.0005` warmup/ramp.
  - `qwen3_dflash2.py` & `config.py`: `Qwen3DFlash2Model` (`DFlash2DraftModel` alias) with causal SWA-2048 `FlexAttention`, `head_dim=128` override (vs Qwen4 target `256`), and slot-0 anchor discard (`[:, :, 1:, :]`).
- **Zero-Disk Online Streaming (`deepspec/data/online_tap_dataset.py` + `scripts/tap_server.py`)**:
  - Streams `DSTAP002` binary BF16 hidden taps (`[19, 23, 27, 31, 35]` + final layer) live from GPUs `0–3` to FSDP trainer ranks on GPUs `4–7`, eliminating 38–73 TiB disk caches.
- **Trainer & Evaluator (`deepspec/trainer/dflash2_trainer.py`, `deepspec/eval/dflash2/evaluator.py`)**:
  - `Qwen3DFlash2Trainer` streams only the ~2.03 GB `embed_tokens` + `lm_head` tensors via `safetensors.safe_open` (saving ~400 GB host RAM across FSDP ranks), supports warm-starting from `RadixArk/Qwen4-35B-A3B-Dflash2`, and auto-exports `<step_*>/serving_dflash2/` (exact 81 BF16 tensors / `395,158,784` params).
  - `Qwen3DFlash2Evaluator` plugs directly into `eval.py --enable-thinking` across all 9 `DeepSpec` benchmarks.
- **Configs (`config/dflash2/`)**:
  - `dflash2_qwen4_35b_a3b_public.py` (Stage-1 from-scratch 6-epoch reproduction)
  - `dflash2_qwen4_35b_a3b_private.py` (Stage-2 warm-start from `RadixArk/Qwen4-35B-A3B-Dflash2` on 85/15 private+replay at `lr=1.5e-4`)
- **Quantization, QAT-LoRA & Server Benchmarking (`tools/qwen4_dflash2/scripts/`)**:
  - `prepare_onpolicy_data.py`, `verify_taps_and_sanitize.py`, `qat_lora_nvfp4.py`, `quantize_dflash2.py`, `benchmark_openai_server.py`, `run_deepspec_online_8gpu.sh`, `run_repro_benchmarks.sh`.

## Quick Start (From `DeepSpec/` Root)

```bash
# 1) Run offline self-tests (81-tensor contract, 35-linear whitelist, compound loss, QAT-LoRA STE)
python3 tools/qwen4_dflash2/scripts/verify_taps_and_sanitize.py self-test
python3 tools/qwen4_dflash2/scripts/quantize_dflash2.py audit-whitelist
python3 tools/qwen4_dflash2/scripts/qat_lora_nvfp4.py self-test

# 2) Build Docker stack & regenerate on-policy Qwen4 <think> traces
docker compose -f tools/qwen4_dflash2/docker/docker-compose.yml build
python3 tools/qwen4_dflash2/scripts/prepare_onpolicy_data.py build-public-prompts \
  --total-prompts 100000 --output ./artifacts/datasets/public_prompts_100k.jsonl
python3 tools/qwen4_dflash2/scripts/prepare_onpolicy_data.py regen-onpolicy \
  --input ./artifacts/datasets/public_prompts_100k.jsonl \
  --output ./artifacts/datasets/qwen4_public_onpolicy_regen.jsonl

# 3) Launch 8-GPU zero-disk online training (Stage-1 public or Stage-2 private)
bash tools/qwen4_dflash2/scripts/run_deepspec_online_8gpu.sh --stage public
bash tools/qwen4_dflash2/scripts/run_deepspec_online_8gpu.sh --stage private

# 4) Evaluate natively with DeepSpec eval.py OR against live SGLang server
python3 eval.py \
  --target_name_or_path Qwen/Qwen4-35B-A3B \
  --draft_name_or_path ~/checkpoints/deepspec/dflash2_block8_qwen4_35b_a3b_private/step_latest/serving_dflash2 \
  --enable-thinking

# 5) Export FP8 (~534 MB), optional 1-epoch NVFP4 QAT-LoRA, and ModelOpt NVFP4 (~415 MB)
CKPT=~/checkpoints/deepspec/dflash2_block8_qwen4_35b_a3b_private/step_latest/serving_dflash2
python3 tools/qwen4_dflash2/scripts/quantize_dflash2.py fp8 \
  --checkpoint "${CKPT}" --output-dir ./artifacts/checkpoints/qwen4_dflash2_fp8

python3 tools/qwen4_dflash2/scripts/qat_lora_nvfp4.py train \
  --checkpoint "${CKPT}" \
  --target-model Qwen/Qwen4-35B-A3B \
  --train-jsonl ./artifacts/datasets/qwen4_private_85_replay_15.jsonl \
  --output-dir ./artifacts/checkpoints/qwen4_dflash2_qat_bf16

python3 tools/qwen4_dflash2/scripts/quantize_dflash2.py nvfp4-modelopt \
  --checkpoint ./artifacts/checkpoints/qwen4_dflash2_qat_bf16 \
  --target-model Qwen/Qwen4-35B-A3B \
  --calib-jsonl ./artifacts/datasets/qwen4_private_85_replay_15.jsonl \
  --mode w4a16 \
  --output-dir ./artifacts/checkpoints/qwen4_dflash2_nvfp4_w4a16
```
