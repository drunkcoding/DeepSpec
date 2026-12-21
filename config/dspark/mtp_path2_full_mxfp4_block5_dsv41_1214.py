"""Path 2 (Full `mtp.0..2` All-Parameter + MXFP4 `UE8M0` Repack, Native Horizon `block_size=5`) Config.

Path 2 Strategy (`mtp_finetune_mode="full"`):
- Unfreezes all `14.06B` sidecar parameters across `mtp.0..2` — including all `3 x 128 = 384` routed
  experts (`1,152` `w1/w3/w2` projections), `512`-row `wkv` MLA, 4-stream Sinkhorn-20 mHC, `sqrt(softplus)`
  routers, shared experts, `markov_head`, and `[1, 5376]` `confidence_head.proj`.
- Paired with `tools/deepseek_v41_dspark/scripts/path2_full_mxfp4_mtp.py`:
  1) `qat-mxfp4`: 1-epoch mixed `MXFP4` (`1x32` `E2M1 + UE8M0` STE on routed experts) + `MXFP8`
     (`32x32` `E4M3 + UE8M0` STE on dense projections) QAT-LoRA recovery;
  2) `export-full-shards`: packs all updated `2,401` `mtp.*` tensors + `.scale` blocks back into
     `model-00043..00046-of-00048.safetensors` for stock SGLang / vLLM deployment.
"""

import os

from deepspec.trainer import DeepSeekV41DSparkTrainer
from deepspec.utils.constant import BASE_CKPT_DIR, BASE_TB_DIR, DEEPSEEK_V41_FLASH_1214

project_name = "deepspec"
exp_name = "mtp_path2_full_mxfp4_block5_dsv41_1214"
seed = 42

model = dict(
    target_model_name_or_path=DEEPSEEK_V41_FLASH_1214,
    tokenizer_name_or_path=DEEPSEEK_V41_FLASH_1214,
    target_revision_lock="deepseek-v4.1-flash-1214",
    pretrained_draft_path="./artifacts/checkpoints/deepseek_v41_flash_1214_bundled_dspark",
    mtp_finetune_mode="full",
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
    hc_eps=1e-6,
    ffn_type="moe",
    moe_intermediate_size=2304,
    num_routed_experts=128,
    num_experts_per_tok=3,
    num_shared_experts=1,
    router_scoring_func="sqrtsoftplus",
    routed_scaling_factor=1.5,
    swiglu_limit=10.0,
    block_size=5,
    target_layer_ids=[36, 37, 38],
    mask_token_id=128799,
    num_anchors=512,
    markov_rank=256,
    markov_head_type="vanilla",
    confidence_head_alpha=1.0,
    confidence_head_with_markov=True,
    confidence_head_type="linear",
    loss_decay_gamma=4.0,
    ce_loss_alpha=0.1,
    l1_loss_alpha=0.9,
    export_serving_checkpoint=True,
)

train = dict(
    trainer_cls=DeepSeekV41DSparkTrainer,
    lr=1.2e-4,
    warmup_ratio=0.05,
    weight_decay=0.01,
    precision="bf16",
    local_batch_size=1,
    global_batch_size=64,
    num_train_epochs=2,
    max_train_steps=None,
    max_grad_norm=1.0,
    # Use full_shard across 8x 72GB GPUs when all 14.06B draft parameters + FP32 master Adam states are live
    sharding_strategy="full_shard",
    torch_compile=False,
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
    min_loss_tokens=12,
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
