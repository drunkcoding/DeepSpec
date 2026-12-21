# DeepSeek-V4.1-Flash-1214 × Bundled `mtp.0..2` (`512`-Row KV ABI) & DSpark Suite

Native `DeepSpec` (`arXiv:2607.05147`) fine-tuning, shard-repacking (`shards 44–46`; shard `43` stays untouched), `MoE-128 → Dense-13824` SVD/Woodbury warm-start distillation, mixed `MXFP4 + MXFP8` / `NVFP4` `QAT-LoRA`, extended **`block_size = 8`** horizon support, and SM120 Hardware-Aware Prefix Scheduler (`STS`) calibration for **`deepseek-ai/DeepSeek-V4.1-Flash-1214`**.

## 1. Exact `512`-Row `mtp.0..2` (`2,401` Keys, Shards `44–46`) Architecture Alignment

Unlike DeepSeek-V2/V3 MLA (`576 = 512 + 64` concatenated decoupled RoPE), `DeepSeek-V4.1-Flash-1214`'s bundled `mtp.0..2` drafter uses **`512`-row shared-latent CSA2/MLA** with **in-place interleaved RoPE** and **post-attention inverse RoPE (`rope⁻¹`)**:

| Component | Upstream `1214` `mtp.*` Tensor Keys & Dtypes (`shards 44–46`) | `DeepSeekV41DSparkModel` Exact Alignment |
| --- | --- | --- |
| **KV Projection (`512` rows)** | `mtp.{0..2}.attn.wkv.weight` `[512, 5120]` (`F8_E4M3`+`E8M0 [16,160]` or `BF16`) + `kv_norm.weight BF16 [512]` | `RMSNorm_512(wkv(u))` first, then FP32 interleaved RoPE (`θ=10,000`) in-place on `[..., 448:512]`; single `512`-wide latent serves as `K ≡ V` |
| **Q, Sink & Output `rope⁻¹`** | `wq_a [1280,5120]`, `q_norm [1280]`, `wq_b [32768,1280]`, `attn_sink F32 [64]`, `wo_a [8192,4096]`, `wo_b [5120,8192]` | Softmax scale `512^-0.5` with `exp(attn_sink_h - m)` denominator; **`rope⁻¹(o[..., -64:], pos)`** un-rotates output before 8-group `wo_a -> wo_b` |
| **4-Stream Sinkhorn-20 mHC** | `hc_{attn,ffn}_fn F32 [24,20480]`, `_base F32 [24]`, `_scale F32 [3]` | Exact FP32 single-pass Sinkhorn-20 (`eps=1e-20`, `hc_eps=1e-6`), collapsing with previous sublayer's `pre_mix` (`[1,0,0,0]` initially) |
| **MoE-128 Top-3 + 1 Shared** | `experts.{0..127}.{w1,w3} I8 [2304,2560]` + `.scale E8M0 [2304,160]`, `w2 I8 [5120,1152]` + `.scale [5120,72]`; `gate.weight BF16 [128,5120]`, `bias/bias_vl F32 [128]` | `scores = sqrt(softplus(logits))`, `routed_scaling_factor = 1.5`, clamped SwiGLU (`swiglu_limit = 10.0`) |
| **Tap & Semi-AR Heads** | `mtp.0.main_proj.weight [5120,15360]`, `mtp.0.main_norm.weight [5120]`, `mtp.2.norm.weight [5120]`, `mtp.2.markov_head.embed.weight BF16 [129280,256]`, `mtp.2.markov_head.head.weight BF16 [129280,256]`, `mtp.2.confidence_head.proj.weight BF16 [1,5376]` | Stream-mean taps `[36,37,38]` (= layer inputs `37,38,39`), `VanillaMarkov` (`r=256`), and `SingleLinearAcceptPredictor [1, 5376]` |

## 2. Two Strictly Separate Bundled `mtp.0..2` Fine-Tuning Paths

| Dimension | **Path 1: Frozen MXFP4 Experts + Shard Overlay** | **Path 2: Full `14.225B` Trainable + Mixed `MXFP4+MXFP8` QAT-LoRA** |
| --- | --- | --- |
| **Configs (`block5` / `block8`)** | `config/dspark/mtp_path1_frozen_experts_block{5,8}_dsv41_1214.py` | `config/dspark/mtp_path2_full_mxfp4_block{5,8}_dsv41_1214.py` |
| **CLI Tool** | `tools/deepseek_v41_dspark/scripts/path1_frozen_expert_mtp.py` | `tools/deepseek_v41_dspark/scripts/path2_full_mxfp4_mtp.py` |
| **Trainable Params** | **`635,816,802`** (`4.47%`: all extracted elements minus the frozen `3×128×3×5120×2304 = 13,589,544,960` routed-expert parameters and `768` gate bias buffer elements; `main_proj`, `512`-row MLA, 4-stream mHC, routers, shared experts, norms, Markov, confidence) | **`14,225,361,762`** (`100%` of trainable extracted elements = `14,225,362,530` total minus `768` gate bias buffer; including all `3 × 128` routed experts; FSDP `full_shard`) |
| **Expert Quantization Noise** | **Zero (`max|Δ| == 0`)** — copies all `2,304` original `I8 + E8M0` expert tensors bit-for-bit from upstream shards `44–46` | 1-epoch mixed `1×32 MXFP4` (`E2M1 + UE8M0` STE on `1,152` expert linears) + `32×32 MXFP8` (`E4M3 + UE8M0` STE on `25` dense linears) QAT-LoRA |
| **Hardware Topologies** | `rolling`, `disagg`, **and single-node `colocated`** (`~4.6 GiB/GPU` training state) | `rolling` or `disagg` (`8× 72GB` dedicated FSDP `full_shard`) |
| **Output Artifact** | Drop-in `model-00044..00046-of-00048.safetensors` + updated `config.json` (`dspark_block_size = 5` or `8`); shard `43` untouched | Drop-in `model-00044..00046-of-00048.safetensors` + updated `config.json` (`dspark_block_size = 5` or `8`); shard `43` untouched |

### Path 1 Commands (`path1_block5` or `path1_block8`)

```bash
# End-to-end Path 1 (extract -> train dense/MLA/mHC/router/shared/heads -> bit-exact expert overlay shards 44..46; shard 43 untouched)
bash tools/deepseek_v41_dspark/scripts/run_dsv41_dspark_pipeline.sh \
  --stage path1_block8 \
  --topology rolling

# Or run standalone Path 1 audit & shard overlay export:
python3 tools/deepseek_v41_dspark/scripts/path1_frozen_expert_mtp.py audit --block-size 8
python3 tools/deepseek_v41_dspark/scripts/path1_frozen_expert_mtp.py export-overlay \
  --checkpoint ~/checkpoints/deepspec/mtp_path1_frozen_experts_block8_dsv41_1214/step_latest/serving_dspark \
  --upstream-model deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --output-dir ./artifacts/checkpoints/mtp_path1_block8_shards_44_46 \
  --block-size 8
```

### Path 2 Commands (`path2_block5` or `path2_block8`)

```bash
# End-to-end Path 2 (extract -> full 14.225B BF16 FSDP -> 1-epoch mixed MXFP4+MXFP8 QAT-LoRA -> full 2,401-key repack; shards 44..46)
bash tools/deepseek_v41_dspark/scripts/run_dsv41_dspark_pipeline.sh \
  --stage path2_block8 \
  --topology rolling

# Or run standalone Path 2 mixed MXFP4+MXFP8 QAT-LoRA & full shard repacker:
python3 tools/deepseek_v41_dspark/scripts/path2_full_mxfp4_mtp.py qat-mxfp4 \
  --checkpoint ~/checkpoints/deepspec/mtp_path2_full_mxfp4_block8_dsv41_1214/step_latest/serving_dspark \
  --target-model deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --target-cache ./artifacts/cache/dsv41_1214_rolling/shard_000 \
  --output-dir ./artifacts/checkpoints/mtp_path2_block8_qat_bf16

python3 tools/deepseek_v41_dspark/scripts/path2_full_mxfp4_mtp.py export-full-shards \
  --checkpoint ./artifacts/checkpoints/mtp_path2_block8_qat_bf16 \
  --upstream-model deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --output-dir ./artifacts/checkpoints/mtp_path2_block8_shards_44_46 \
  --block-size 8
```

## 3. Serving `block_size = 8` (`9`-Token Verify Window) in SGLang & vLLM

Because `mtp.0..2` uses parallel block drafting (`[anchor, mask × B]`, differentiated only by RoPE positions `p+1..p+B` and sequential `markov_head` conditioning), **zero weight shapes depend on `block_size`**. When deploying `block_size = 8`:
- `export-overlay` / `export-full-shards` writes `"dspark_block_size": 8` into `config.json` (`text_config`).
- In SGLang / vLLM, `--speculative-num-draft-tokens` counts the **total target verification width (`1 + block_size`)**:
  - For `dspark_block_size = 5`: `--speculative-num-draft-tokens 6` (`1` bonus + `5` drafted).
  - For `dspark_block_size = 7`: `--speculative-num-draft-tokens 8` (`1` bonus + `7` drafted).
  - For `dspark_block_size = 8`: `--speculative-num-draft-tokens 9` (`1` bonus + `8` drafted).
- Ensure physical SWA ring capacity is `>= 128 + block_size` (`136` rows for `block_size = 8`), and calibrate batch-dependent dynamic confidence thresholds `tau*(B)` (`calibrate_prefix_scheduler.py`) so high-concurrency batches (`B >= 64`) truncate low-confidence tail positions `6..8` automatically.

## 4. Offline Native `1214` Board Run (`block8`, `20`-Step Adaptation Test)

Both Path 1 and Path 2 use the frozen `1214` teacher to generate targets following the DSpark methodology. This is a 20-step adaptation test on a 160-sample slice with different prompts and epochs from upstream training and with `block_size=8` instead of the native `5`. It is not a parity evaluation; no accuracy or speed claims are made.

**Mounts.** Isolated Docker container with 8 GPUs: model at `/data1/models/deepseek-v4.1-flash-1214` read-only, `/dataset` read-only, `/output` writable and set as `$HOME`. Use a separate fresh `/output` for each path; start each run from an empty `/output` with more than 300 GiB free for Path 1 and more than 600 GiB free for Path 2. The launcher checks free space and rejects stale `/output` artifacts. There is no automatic resume or retry.

**Serving source.** Target exact SGLang `v1.0.0` `sglang/srt/models/deepseek_v4.py`, sha256 `fb06d8f6870b19d413c6bacb689b6d25bb0deab0454cad95be32d15c8e49f210`. Generate a temporary copy with the capture hooks and bind-mount it read-only over the same container path; never edit installed source:

```bash
python3 tools/deepseek_v41_dspark/scripts/prepare_sglang_1214_taps.py SOURCE DEST
```

**Plugin.** `/plugin` is required for this recipe only. It must provide `sglang_dsv41_sm120_opt` `0.4.0`; the cache builder imports it and runs it in `stable` mode. It is not vendored.

**Inputs.** `/dataset/requests.jsonl` is not supplied in the repository and must be placed in the mounted `/dataset` directory. Each JSONL row has a `"requests"` list of entries shaped like:

```json
{"id": "req-1", "model_spec": "deepseek-v4.1-flash@no_think", "prompt_tokens": 256, "body": {"messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}], "thinking_enabled": false, "temperature": 0.6, "top_p": 0.95}}
```

`prompt_tokens` must be in the range 256 to 512, `messages` must contain only system/user messages and end with a user message, `thinking_enabled` must be `false`, and `temperature`/`top_p` must be valid sampling values. `native_cache_1214.py` selects exactly `160` distinct eligible no-think IDs, regenerates features with the frozen target in SGLang using each request's original `temperature`/`top_p`, with max `128` generation tokens and no speculative decoding, and verifies exact input IDs, post-mean taps of layers `36` to `38`, and the final norm.

**Two independent runs:**

```bash
bash tools/deepseek_v41_dspark/scripts/board_finetune_1214.sh path1
bash tools/deepseek_v41_dspark/scripts/board_finetune_1214.sh path2
```

Knobs: `block_size=8`, `global_batch_size=8`, `local_batch_size=1`, `num_anchors=16`, `max_train_steps=20`, `num_train_epochs=1`, `torch_compile=false`, log every step. Checkpoints are saved at steps 10 and 20; there is no automatic resume. Export goes to `/output/export`. Path 1 freezes `3×128×3×5120×2304 = 13,589,544,960` routed-expert parameters and trains `635,816,802`; Path 2 trains `14,225,361,762` (extracted total `14,225,362,530` minus `768` gate bias buffer elements). Mixed `MXFP4+MXFP8` QAT is Path 2 only.

**Temporary cache files.** During cache generation, per-sample rows are written under `/output/cache/_tmp/native_cache_1214_*/items` with `results.jsonl` in the same temporary directory. These files are temporary: they are not reused automatically on a new run, and the temporary directory is cleaned up when cache generation succeeds. Follow `/output/run.log`. This board script covers only the 160-sample adaptation slice; full-data training needs a larger `--count` and step budget.
