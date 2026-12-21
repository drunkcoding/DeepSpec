# DeepSeek-V4.1-Flash-1214 × DSpark Training, Quantization & SM120 Calibration Suite

Native `DeepSpec` (`arXiv:2607.05147`) end-to-end training, sidecar extraction, MoE-to-Dense SVD/Cholesky warm-start distillation, `BF16` → `FP8` → `NVFP4`/`MXFP4` `QAT-LoRA` quantization, and SM120 Hardware-Aware Prefix Scheduler (`STS`) calibration pipeline for **`deepseek-ai/DeepSeek-V4.1-Flash-1214`** (`arXiv:2609.19969`).

## 1. Verified `DeepSeek-V4.1-Flash-1214` & Native `DSpark` Architecture Contract

| Parameter | Target (`DeepSeek-V4.1-Flash-1214`) | Native `DSpark` Sidecar (`MoE-128`) | Compact High-Batch `Dense-MLA-RNN` |
| --- | --- | --- | --- |
| **Backbone** | `40` CED layers (`20` enc + `20` dec), `552B` MoE + `196B` Engram (`48` shards, `510.30 GB`) | `3` MLA-SWA-128 stages (`layers.0..2`), shares frozen `embed_tokens` & `lm_head` | `3` MLA-SWA-128 stages (`ffn_type="dense"`) |
| **Hidden / Vocab** | `H = 5120`, `V = 129280`, `4` mHC parallel residual streams | `H = 5120`, `V = 129280`, `fc: 15360 -> 5120` + `hidden_norm` | `H = 5120`, `V = 129280`, `fc: 15360 -> 5120` + `hidden_norm` |
| **Attention** | Shared-latent MLA (`512` KV latent + `64` decoupled RoPE, `q_lora=1280`, 8-grp `o_lora=1024`) | Identical shared-latent MLA + **bidirectional** block-5 + `SWA-128` context | Identical shared-latent MLA + **bidirectional** block-5 + `SWA-128` context |
| **FFN / Experts** | `384` routed top-6 + `1` shared (`I_moe = 2304`), MXFP4 experts + FP8 dense | `128` routed top-3 + `1` shared (`I_moe = 2304`, `14.06B` params, `1,173` quantizable linears) | Dense SwiGLU (`I = 13824 = 2304 shared + 11520 SVD-distilled`, `996.2M` params, `21` quantizable linears, `~590 MiB` NVFP4) |
| **Tap Contract** | Post-layers `[36, 37, 38]` (= layer inputs `37, 38, 39`) | **Mean across the 4 mHC streams** (`--no-enable-decoder-swa-bounded-replay`) | **Mean across the 4 mHC streams** (`--no-enable-decoder-swa-bounded-replay`) |
| **Heads & Block** | Continuous `reasoning_effort=1..100`, `T=1.0`, `top_p=0.95` | `block_size=5` (`mask_token_id=128799`), `VanillaMarkov` (`r=256`) + `AcceptRatePredictor` | `block_size=5`, step-0 warm-started `RNNHead` (`r=256`) + `AcceptRatePredictor` |

## 2. Three Critical Engineering Guardrails

1. **`8× 72GB` (`576 GB` VRAM) Hardware Roofline**: With the `188.8 GiB` FP8 Engram tables (`layers 1, 14`) offloaded to pinned host RAM (`--engram-config '{"placement": "cpu"}'`), `DeepSeek-V4.1-Flash-1214` GPU weights require **`~298 GiB` VRAM** (`~37.25 GiB/GPU` across 8 GPUs) and **cannot fit on 4× 72GB GPUs (`288 GiB < 298 GiB` → OOM)**. Use:
   - **Single-Node `8× 72GB` Rolling-Shard Mode (`--topology rolling`)**: Phase A uses all 8 GPUs to extract rolling `20K`-sample `TargetCache` v2 shards (`~3.05 TiB/shard` at `4096` seq len); Phase B uses all 8 GPUs for `DeepSeekV41DSparkTrainer` FSDP `shard_grad_op` (streaming only the `2.65 GB` `embed_tokens` + `lm_head` tensors from safetensors).
   - **Two-Node `8+8` Disaggregated Online Mode (`--topology disagg`)**: Node A serves `tap_server_dsv41.py serve`; Node B streams zero-disk `DSTAP002` taps via `OnlineTapDataset`.
   - **Single-Node Colocated Low-VRAM Mode (`--topology colocated`)**: Freezes routed MoE experts (`model.freeze_experts_for_colocated=True`) and trains MLA + `fc` + `MarkovHead` + `ConfidenceHead` inside the `~34.75 GiB/GPU` free VRAM headroom.
2. **Mandatory Full-Prefill SWA Taps**: SGLang enables `--enable-decoder-swa-bounded-replay` by default, computing late decoder layers over only the trailing `128` tokens. Both `docker-compose.yml` and `tap_server_dsv41.py` enforce `enable_decoder_swa_bounded_replay=False` so all supervised anchors receive exact full-prefill hidden states.
3. **Strict `1214` Revision Lock (`rev 8108c1f477ea`)**: `1017` and `1214` share identical tensor names and shapes across all `96,085` tensors, but `1017` DSpark draft weights severely degrade acceptance on `1214` due to RL and parallel tool-calling distribution shift. `extract_bundled_dspark_1214.py` explicitly blocks `1017` checkpoints.

## 3. Step-by-Step Workflow

### Step 1 — Extract Bundled `1214` DSpark Sidecar (Warm-Start Anchor)

```bash
python3 tools/deepseek_v41_dspark/scripts/extract_bundled_dspark_1214.py extract \
  --source-model deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --output-dir ./artifacts/checkpoints/deepseek_v41_flash_1214_bundled_dspark
```

### Step 2 — Regenerate On-Policy `1214` Traces (`reasoning_effort=100`) & 85/15 Blend

```bash
# Launch 8-GPU SGLang DP8+EP8 server with CPU Engram offload
docker compose -f tools/deepseek_v41_dspark/docker/docker-compose.yml --profile regen up -d

# Regenerate private & public replay prompts at reasoning_effort=100, T=1.0, top_p=0.95
python3 tools/deepseek_v41_dspark/scripts/prepare_onpolicy_dsv41.py regenerate \
  --input-jsonl ./artifacts/datasets/private_prompts.jsonl \
  --output-jsonl ./artifacts/datasets/dsv41_1214_private_regen.jsonl \
  --reasoning-effort 100 --temperature 1.0 --top-p 0.95

python3 tools/deepseek_v41_dspark/scripts/prepare_onpolicy_dsv41.py blend \
  --private-jsonl ./artifacts/datasets/dsv41_1214_private_regen.jsonl \
  --public-replay-jsonl ./artifacts/datasets/dsv41_1214_public_onpolicy_regen.jsonl \
  --output-jsonl ./artifacts/datasets/dsv41_1214_private_85_replay_15.jsonl \
  --private-ratio 0.85
```

### Step 3 — Warm-Start Distill (for `Dense-MLA-RNN`), Train `BF16`, Run `QAT-LoRA` & Export `FP8` / `NVFP4` / `MXFP4`

```bash
# Optional standalone MoE-128 -> Dense-13824 SwiGLU SVD/Cholesky + VanillaMarkov -> RNNHead warm-start
# (also triggered automatically by run_dsv41_dspark_pipeline.sh --stage dense_mla_rnn or rank 0 of train.py)
python3 tools/deepseek_v41_dspark/scripts/distill_moe_to_dense_dspark.py distill \
  --moe-sidecar ./artifacts/checkpoints/deepseek_v41_flash_1214_bundled_dspark \
  --output-dir ./artifacts/checkpoints/deepseek_v41_flash_1214_distilled_dense_mla_rnn \
  --method svd_hybrid

# Native 128-expert Top-3 MoE DSpark domain adaptation (Single-Node 8x 72GB Rolling-Shard)
bash tools/deepseek_v41_dspark/scripts/run_dsv41_dspark_pipeline.sh \
  --stage private \
  --topology rolling

# High-Concurrency SM120 Compact Dense-MLA + RNNHead + ConfidenceHead variant (warm-started from distilled 1214)
bash tools/deepseek_v41_dspark/scripts/run_dsv41_dspark_pipeline.sh \
  --stage dense_mla_rnn \
  --topology rolling
```

### Step 4 — Evaluate Acceptance & Solve SM120 `DP8+EP8` Dynamic Thresholds `tau*(B)`

```bash
DRAFT_ARCH=dense bash tools/deepseek_v41_dspark/scripts/run_dsv41_benchmarks.sh \
  ./artifacts/checkpoints/dspark_dense_mla_rnn_block5_deepseek_v41_flash_1214_nvfp4_w4a16
```
