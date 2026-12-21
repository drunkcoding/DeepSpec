"""Stage-2 Private On-Policy Domain Adaptation Config for DeepSeek-V4.1-Flash-1214 DSpark.

Warm-starts strictly from `DeepSeek-V4.1-Flash-1214`'s bundled 3-stage DSpark sidecar
(extracted via `tools/deepseek_v41_dspark/scripts/extract_bundled_dspark_1214.py` — NEVER
cross-pair `1017` DSpark weights with `1214`, as RL & parallel tool-calling distribution
shift severely degrades acceptance).

Fine-tunes for 2 epochs (`lr=1.5e-4`) on an 85% private on-policy `1214` (`reasoning_effort=100`,
`temperature=1.0`, `top_p=0.95`, preserving `<think>` + parallel tool calls) + 15% public replay
mixture (`dsv41_1214_private_85_replay_15.jsonl`). For colocated single-node low-VRAM fine-tuning
inside the ~34.75 GiB/GPU headroom alongside a live 8-GPU tap server, pass:
  `--opts model.freeze_experts_for_colocated=True train.torch_compile=False`
"""

import os

from deepspec.trainer import DeepSeekV41DSparkTrainer
from deepspec.utils.constant import BASE_CKPT_DIR, BASE_TB_DIR, DEEPSEEK_V41_FLASH_1214

project_name = "deepspec"
exp_name = "dspark_block5_deepseek_v41_flash_1214_private"
seed = 42

model = dict(
    target_model_name_or_path=DEEPSEEK_V41_FLASH_1214,
    tokenizer_name_or_path=DEEPSEEK_V41_FLASH_1214,
    target_revision_lock="deepseek-v4.1-flash-1214",
    pretrained_draft_path="./artifacts/checkpoints/deepseek_v41_flash_1214_bundled_dspark",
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
    lr=1.5e-4,
    warmup_ratio=0.05,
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
