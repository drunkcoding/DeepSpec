"""Stage-1 Public BF16 Reproduction Config for DeepSeek-V4.1-Flash-1214 DSpark in DeepSpec.

Native `DeepSeek-V4.1-Flash-1214` (`arXiv:2607.05147` + `arXiv:2609.19969`) DSpark specification:
- Target model: `deepseek-ai/DeepSeek-V4.1-Flash-1214` (40 CED layers: 20 encoder + 20 decoder,
  `vocab_size=129280`, `hidden_size=5120`, 4 mHC parallel residual streams).
- Draft trunk: 3 MLA-SWA-128 layers (`num_attention_heads=64`, shared KV latent `kv_latent_dim=512`
  + `qk_rope_head_dim=64`, `q_lora_rank=1280`, 8-group `o_lora_rank=1024`, `sliding_window=128`)
  with 128 routed experts (top-3) + 1 shared expert (`moe_intermediate_size=2304`).
- Taps & semi-autoregressive heads: post-layer indices `[36, 37, 38]` (= layer inputs `37, 38, 39`
  mean across the 4 mHC residual streams), `block_size=5` proposals (target verifies 1 anchor + 5
  proposals = 6 tokens), bidirectional draft block + SWA-128 context FlexAttention,
  `mask_token_id=128799`, `markov_rank=256` (`vanilla`), and `AcceptRatePredictor`
  (`confidence_head_alpha=1.0`, `confidence_head_with_markov=True`).
- Compound objective: decayed CE (`ce_loss_alpha=0.1`) + exact rejection-sampling L1
  (`l1_loss_alpha=0.9`, `loss_decay_gamma=4.0`) + binary prefix-acceptance BCE (`1.0`).

Hardware execution modes on 8x 72GB GPUs (`576 GB` VRAM; V4.1-Flash-1214 requires ~298 GiB VRAM
across 8 GPUs with 188.8 GiB CPU Engram offload and cannot fit on 4x 72GB GPUs):
1. Single-Node 8x 72GB Rolling-Shard Mode: set `data.target_cache_path` to each rolling 20K-sample
   `TargetCache` (~3.05 TiB/shard at 4096 len, built with `--no-enable-decoder-swa-bounded-replay`).
2. Two-Node (8+8 GPUs) Disaggregated Zero-Disk Mode: leave `data.target_cache_path=None` and point
   `data.online_tap_host` at Node A running `tools/deepseek_v41_dspark/scripts/tap_server_dsv41.py`
   (add `--opts train.sharding_strategy=hybrid_shard_zero2` for multi-node FSDP).
"""

import os

from deepspec.trainer import DeepSeekV41DSparkTrainer
from deepspec.utils.constant import BASE_CKPT_DIR, BASE_TB_DIR, DEEPSEEK_V41_FLASH_1214

project_name = "deepspec"
exp_name = "dspark_block5_deepseek_v41_flash_1214_public"
seed = 42

model = dict(
    target_model_name_or_path=DEEPSEEK_V41_FLASH_1214,
    tokenizer_name_or_path=DEEPSEEK_V41_FLASH_1214,
    target_revision_lock="deepseek-v4.1-flash-1214",
    pretrained_draft_path=None,
    num_target_layers=40,
    num_draft_layers=3,
    hidden_size=5120,
    vocab_size=129280,
    # Shared-latent MLA-SWA-128 geometry
    num_attention_heads=64,
    kv_latent_dim=512,
    qk_rope_head_dim=64,
    q_lora_rank=1280,
    o_lora_rank=1024,
    o_num_groups=8,
    sliding_window=128,
    # Native 128-expert top-3 + 1 shared MoE FFN
    ffn_type="moe",
    moe_intermediate_size=2304,
    num_routed_experts=128,
    num_experts_per_tok=3,
    num_shared_experts=1,
    routed_scaling_factor=2.5,
    # DSpark block-5 semi-autoregressive contract
    block_size=5,
    target_layer_ids=[36, 37, 38],
    mask_token_id=128799,
    num_anchors=512,
    markov_rank=256,
    markov_head_type="vanilla",
    confidence_head_alpha=1.0,
    confidence_head_with_markov=True,
    # DeepSpec compound DSpark objective (arXiv:2607.05147)
    loss_decay_gamma=4.0,
    ce_loss_alpha=0.1,
    l1_loss_alpha=0.9,
    freeze_experts_for_colocated=False,
    freeze_backbone_for_ablation=False,
    export_serving_checkpoint=True,
)

train = dict(
    trainer_cls=DeepSeekV41DSparkTrainer,
    lr=6.0e-4,
    warmup_ratio=0.04,
    weight_decay=0.01,
    precision="bf16",
    local_batch_size=1,
    global_batch_size=128,
    num_train_epochs=6,
    max_train_steps=None,
    max_grad_norm=1.0,
    sharding_strategy="shard_grad_op",
    torch_compile=True,
)

logging = dict(
    logging_steps=10,
    checkpointing_steps=2000,
)

data = dict(
    # Single-node 8x72GB rolling-shard mode: pass `--opts data.target_cache_path=./artifacts/cache/dsv41_shard_00`
    # Two-node (8+8) zero-disk mode: keep `target_cache_path=None` and set `online_tap_host` to Node A IP
    target_cache_path=None,
    train_jsonl_path="./artifacts/datasets/dsv41_1214_public_onpolicy_regen.jsonl",
    online_tap_scheme="http",
    online_tap_host="127.0.0.1",
    online_tap_port=18200,
    train_only_last_turn=True,
    min_loss_tokens=8,
    chat_template="deepseek_v41",
    max_length=4096,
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
