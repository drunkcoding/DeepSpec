"""Path 1 (Frozen MXFP4 Experts, Extended Horizon `block_size=8`) Bundled `mtp.0..2` Fine-Tuning Config.

Extends `DeepSeek-V4.1-Flash-1214`'s bundled `mtp.0..2` proposal horizon from `5` -> `8` draft tokens
(`6` -> `9` target verify rows, `--speculative-num-draft-tokens 9` in SGLang, physical SWA ring `136`
rows) with ZERO weight tensor shape changes:
- Because `mtp.0..2` is a parameter-free block drafter (distinguishing slots `1..8` solely via in-place
  RoPE positions `p+1..p+8` inside the bidirectional draft block + sequential `markov_head` rollout),
  every weight tensor in shards `43-46` keeps its exact shape while `loss_decay_gamma=5.5` supervises
  positions `6, 7, 8` that were unseen during upstream `block_size=5` pretraining, and recalibrates
  `confidence_head.proj` (`[1, 5376]`) across all 8 slots.
"""

import os

from config.dspark.mtp_path1_frozen_experts_block5_dsv41_1214 import (
    data as _base_data,
    logging as _base_logging,
    model as _base_model,
    project_name,
    seed,
    train as _base_train,
)
from deepspec.utils.constant import BASE_CKPT_DIR, BASE_TB_DIR

exp_name = "mtp_path1_frozen_experts_block8_dsv41_1214"

model = {
    **_base_model,
    "block_size": 8,
    # Gentler positional decay (exp(-7/5.5) = 0.280 vs exp(-7/4.0) = 0.174) so slots 6..8 converge fast
    "loss_decay_gamma": 5.5,
}

train = {**_base_train}
logging = {**_base_logging}
data = {
    **_base_data,
    "min_loss_tokens": 16,
}


def finalize_cfg(cfg):
    logging_cfg = dict(cfg["logging"])
    p_name = str(cfg["project_name"])
    e_name = str(cfg["exp_name"])
    logging_cfg["checkpoint_dir"] = os.path.join(BASE_CKPT_DIR, p_name, e_name)
    logging_cfg["tensorboard_dir"] = os.path.join(BASE_TB_DIR, p_name, e_name)
    cfg["logging"] = logging_cfg
    return cfg
