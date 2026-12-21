"""Stage-1 Public BF16 Reproduction Config for Qwen4-35B-A3B DFlash2 in DeepSpec.

Combines:
- Official RadixArk/Qwen4-35B-A3B-Dflash2 architecture (5 causal GQA layers, H=2048, I=6144,
  16Q/2KV, head_dim=128, sliding_window=2048, block_size=8 [1 anchor + 7 proposals],
  conv_kernel_size=2, conv_group_size=16, selector_rank=256, selector_top_k=16,
  upper-half QSA+MoE taps [19, 23, 27, 31, 35]).
- DeepSpec training advantages: FP32-master-weight BF16Optimizer, FSDP hybrid/grad-op sharding,
  compiled 512-anchor FlexAttention, exact rejection-sampling L1 term (`l1_loss_alpha=0.15`) +
  live `tau_probabilistic`, SpecForge selector warmup/ramp (`0.0005`), and zero-disk online
  hidden-state streaming from `tap_server.py` (GPUs 0..3 -> GPUs 4..7).
"""

import os

from deepspec.trainer import Qwen3DFlash2Trainer
from deepspec.utils.constant import BASE_CKPT_DIR, BASE_TB_DIR, QWEN_4_35B_A3B

project_name = "deepspec"
exp_name = "dflash2_block8_qwen4_35b_a3b_public"
seed = 42

model = dict(
    target_model_name_or_path=QWEN_4_35B_A3B,
    tokenizer_name_or_path=QWEN_4_35B_A3B,
    pretrained_draft_path=None,
    architecture_name="DFlash2DraftModel",
    num_draft_layers=5,
    hidden_size=2048,
    intermediate_size=6144,
    num_attention_heads=16,
    num_key_value_heads=2,
    head_dim=128,
    vocab_size=248320,
    sliding_window=2048,
    is_causal=True,
    block_size=8,
    target_layer_ids=[19, 23, 27, 31, 35],
    mask_token_id=248077,
    num_anchors=512,
    conv_kernel_size=2,
    conv_group_size=16,
    selector_rank=256,
    selector_top_k=16,
    selector_type="standard",
    # Compound loss: arXiv:2602.06036 decayed CE + DeepSpec rejection L1 + strict Top-16 selector CE
    loss_decay_gamma=4.0,
    ce_loss_alpha=1.0,
    l1_loss_alpha=0.15,
    selector_loss_alpha=1.0,
    selector_miss_policy="strict",
    selector_warmup_ratio=0.0005,
    selector_ramp_ratio=0.0005,
    selector_stop_gradient=False,
    confidence_head_alpha=0.0,
    export_serving_checkpoint=True,
)

train = dict(
    trainer_cls=Qwen3DFlash2Trainer,
    lr=6.0e-4,
    warmup_ratio=0.04,
    weight_decay=0.01,
    precision="bf16",
    local_batch_size=1,
    global_batch_size=64,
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
    # Set `train_jsonl_path` for zero-disk OnlineTapDataset, OR `target_cache_path` for offline CacheDataset
    train_jsonl_path="./artifacts/datasets/qwen4_public_onpolicy_regen.jsonl",
    target_cache_path=None,
    online_tap_scheme="http",
    online_tap_host="127.0.0.1",
    online_tap_port=18100,
    train_only_last_turn=True,
    min_loss_tokens=8,
    chat_template="qwen4",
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
