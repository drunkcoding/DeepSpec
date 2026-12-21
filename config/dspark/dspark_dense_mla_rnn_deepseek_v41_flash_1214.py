"""High-Concurrency SM120 Compact Dense-MLA + RNN + ConfidenceHead DSpark Config (`DeepSeek-V4.1-Flash-1214`).

Engineered specifically for high-throughput `DP8+EP8` serving on `8x RTX PRO 5000 72GB Blackwell (sm_120)`
(`B >= 220..512`), where the native 128-expert MoE DSpark sidecar (~7.6-8.5 GB) suffers draft MoE
weight-bandwidth contention and uncalibrated SPS verify overhead:
1. `ffn_type="dense"` (`intermediate_size=13824 = 6 x 2304`, matching `--draft-arch dense_mla`):
   replaces the 128 routed experts per stage with a single coalesced SwiGLU MLP (`996,229,248`
   sidecar params -> `~1.86 GiB` BF16 / `~590 MiB` in NVFP4/MXFP4 vs `14.06B` / `~7.6-8.5 GB`
   MoE-128, fitting cleanly inside SM120 L2/DRAM streaming bandwidth at `B=512`).
2. Warm-Start MoE-128 -> Dense-13824 Expert Distillation (`distill_from_moe_sidecar_path`):
   - Transfers `fc`, `hidden_norm`, `norm`, all 3 shared-latent `MLA-SWA-128` blocks, layer norms,
     and `AcceptRatePredictor` (`confidence_head`) verbatim from the `1214` bundled sidecar.
   - Preserves `shared_experts` (`2304` channels) losslessly in `[0:2304]` and distills all `128`
     routed experts into `[2304:13824]` (`11,520` channels) via router-weighted Hamilton rank
     allocation + gate-collinear rank-1 QR/SVD bilinear neuron fusion (`distill_method="svd_hybrid"`),
     followed by closed-form Prior-Anchored Cholesky Ridge Refit on `down_proj`.
   - Transfers `VanillaMarkov` (`markov_w1`, `markov_w2`) into `RNNHead` with optimal `tanh` gain so
     step-0 logits match `VanillaMarkov` (`>0.995` cosine) before recurrent fine-tuning begins.
3. `confidence_head_alpha=1.0`: feeds `tools/deepseek_v41_dspark/scripts/calibrate_prefix_scheduler.py`
   to solve batch-dependent dynamic truncation thresholds `tau*(B)` (`compact` verify mode).
"""

import os

from deepspec.trainer import DeepSeekV41DSparkTrainer
from deepspec.utils.constant import BASE_CKPT_DIR, BASE_TB_DIR, DEEPSEEK_V41_FLASH_1214

project_name = "deepspec"
exp_name = "dspark_dense_mla_rnn_block5_deepseek_v41_flash_1214"
seed = 42

model = dict(
    target_model_name_or_path=DEEPSEEK_V41_FLASH_1214,
    tokenizer_name_or_path=DEEPSEEK_V41_FLASH_1214,
    target_revision_lock="deepseek-v4.1-flash-1214",
    # Materialized warm-start checkpoint path (auto-built on rank 0 from `distill_from_moe_sidecar_path` if missing)
    pretrained_draft_path="./artifacts/checkpoints/deepseek_v41_flash_1214_distilled_dense_mla_rnn",
    distill_from_moe_sidecar_path="./artifacts/checkpoints/deepseek_v41_flash_1214_bundled_dspark",
    distill_method="svd_hybrid",
    distill_calib_samples=4096,
    distill_val_samples=1024,
    distill_ridge_lambda=0.05,
    distill_collinear_cosine=0.85,
    ignore_mismatched_sizes=False,
    num_target_layers=40,
    num_draft_layers=3,
    hidden_size=5120,
    vocab_size=129280,
    num_attention_heads=64,
    kv_latent_dim=512,
    qk_rope_head_dim=64,
    rope_in_place=True,
    rope_interleaved=True,
    use_attn_sink=True,
    q_lora_rank=1280,
    o_lora_rank_per_group=1024,
    o_num_groups=8,
    sliding_window=128,
    rope_theta=10000.0,
    rms_norm_eps=1e-20,
    hc_mult=4,
    hc_sinkhorn_iters=20,
    # Compact Dense SwiGLU FFN (`dense_mla`, 13824 = 2304 shared + 11520 distilled routed subspace)
    ffn_type="dense",
    intermediate_size=13824,
    swiglu_limit=10.0,
    block_size=5,
    target_layer_ids=[36, 37, 38],
    mask_token_id=128799,
    num_anchors=512,
    # Recurrent multi-step Markov head + Markov-conditioned ConfidenceHead
    markov_rank=256,
    markov_head_type="rnn",
    confidence_head_type="linear",
    confidence_head_alpha=1.0,
    confidence_head_with_markov=True,
    loss_decay_gamma=4.0,
    ce_loss_alpha=0.1,
    l1_loss_alpha=0.9,
    freeze_experts_for_colocated=False,
    freeze_backbone_for_ablation=False,
    export_serving_checkpoint=True,
)

train = dict(
    trainer_cls=DeepSeekV41DSparkTrainer,
    lr=2.5e-4,
    warmup_ratio=0.04,
    weight_decay=0.01,
    precision="bf16",
    local_batch_size=1,
    global_batch_size=64,
    num_train_epochs=2,
    max_train_steps=None,
    max_grad_norm=1.0,
    sharding_strategy="shard_grad_op",
    torch_compile=True,
)

logging = dict(
    logging_steps=10,
    checkpointing_steps=1000,
)

data = dict(
    target_cache_path=None,
    train_jsonl_path="./artifacts/datasets/dsv41_1214_private_85_replay_15.jsonl",
    online_tap_scheme="http",
    online_tap_host="127.0.0.1",
    online_tap_port=18200,
    train_only_last_turn=True,
    min_loss_tokens=8,
    chat_template="deepseek_v41",
    max_length=8192,
    num_workers=4,
)


def finalize_cfg(cfg):
    logging_cfg = dict(cfg["logging"])
    p_name = str(cfg["project_name"])
    e_name = str(cfg["exp_name"])
    logging_cfg["checkpoint_dir"] = os.path.join(BASE_CKPT_DIR, p_name, e_name)
    logging_cfg["tensorboard_dir"] = os.path.join(BASE_TB_DIR, p_name, e_name)
    cfg["logging"] = logging_cfg
    return cfg
