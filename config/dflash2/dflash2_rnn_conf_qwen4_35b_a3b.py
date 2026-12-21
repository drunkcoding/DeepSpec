"""Ablation Experiment Config: DFlash2 + RNNTopKSelector + AcceptRatePredictor on Qwen4-35B-A3B.

Purpose:
  Benchmark two DeepSpec extensions (`arXiv:2607.05147`) fused onto DFlash2's 1-pass
  dynamic-conv backbone (`RadixArk/Qwen4-35B-A3B-Dflash2`):
    1. `RNNTopKSelector` (`selector_type="rnn"`, +2.03M params = +0.51%):
       Replaces memoryless 1st-order predecessor bigrams with a residual GRU prefix state
       `ctx_t = A(x_{t-1}) * H(h_t) + W_rnn(tanh(o_t))` over Top-16 candidates (`W_rnn`
       zero-initialized so step 0 matches standard DFlash2 bit-identically on warm-start,
       at `15,520x` lower GEMM cost than DSpark's full 248,320-vocab Markov projection).
    2. `AcceptRatePredictor` (`confidence_head_alpha=0.20`, +2,305 params):
       Predicts per-slot acceptance probability `alpha_t = 1 - 0.5 * ||p_draft - p_target||_1`
       from `[h_t; ctx_t]` with `confidence_stop_gradient=True` (so confidence BCE never
       perturbs unary/selector token accuracy), enabling dynamic block early-stopping on
       high-entropy dialogue (`--confidence-threshold 0.25..0.55` in `eval.py`).

Two Ablation Modes:
  - End-to-End Fine-Tune (default): Updates backbone + codebooks + RNN + confidence head.
  - Pure Head-Only Orthogonal Ablation (isolates RNN + ConfidenceHead with fixed unary trunk):
      `python3 train.py --config config/dflash2/dflash2_rnn_conf_qwen4_35b_a3b.py --opts model.freeze_backbone_for_ablation=True --opts train.lr=3e-4`
"""

import os

from deepspec.trainer import Qwen3DFlash2Trainer
from deepspec.utils.constant import (
    BASE_CKPT_DIR,
    BASE_TB_DIR,
    QWEN_4_35B_A3B,
    QWEN_4_35B_A3B_DFLASH2,
)

project_name = "deepspec"
exp_name = "dflash2_rnn_conf_block8_qwen4_35b_a3b"
seed = 42

model = dict(
    target_model_name_or_path=QWEN_4_35B_A3B,
    tokenizer_name_or_path=QWEN_4_35B_A3B,
    # Warm-start from official 81-tensor BF16 checkpoint; set to None for from-scratch ablation
    pretrained_draft_path=QWEN_4_35B_A3B_DFLASH2,
    architecture_name="Qwen3DFlash2Model",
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
    # Enable DeepSpec GRU-state Top-16 selector (+2,032,384 params, zero-init residual W_rnn)
    selector_type="rnn",
    # Set True via `--opts model.freeze_backbone_for_ablation=True` to isolate pure head gains
    freeze_backbone_for_ablation=False,
    # Compound objective: Decayed CE + Exact Rejection L1 + Strict Top-16 Selector + Confidence BCE
    loss_decay_gamma=4.0,
    ce_loss_alpha=1.0,
    l1_loss_alpha=0.15,
    selector_loss_alpha=1.0,
    selector_miss_policy="strict",
    selector_warmup_ratio=0.0,
    selector_ramp_ratio=0.0,
    selector_stop_gradient=False,
    # Enable AcceptRatePredictor (+2,305 params); detach trunk/selector so full-block AL is unperturbed
    confidence_head_alpha=0.20,
    confidence_stop_gradient=True,
    export_serving_checkpoint=True,
)

train = dict(
    trainer_cls=Qwen3DFlash2Trainer,
    lr=1.5e-4,
    warmup_ratio=0.05,
    weight_decay=0.05,
    precision="bf16",
    local_batch_size=1,
    global_batch_size=32,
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
