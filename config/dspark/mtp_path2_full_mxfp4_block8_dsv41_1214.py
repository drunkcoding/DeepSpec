"""Path 2 (Full `mtp.0..2` All-Parameter + MXFP4 `UE8M0` Repack, Extended Horizon `block_size=8`) Config.

Full `14.06B`-parameter `mtp.0..2` adaptation extending `DeepSeek-V4.1-Flash-1214`'s draft block
horizon from `5` -> `8` proposals (`6` -> `9` verify rows, `--speculative-num-draft-tokens 9`),
allowing all `3 x 128` routed experts, `512`-row MLA, 4-stream mHC, `markov_head`, and
`confidence_head.proj` to adapt jointly to long-horizon positions `6, 7, 8` (`loss_decay_gamma=5.5`).
"""

import os

from config.dspark.mtp_path2_full_mxfp4_block5_dsv41_1214 import (
    data as _base_data,
    logging as _base_logging,
    model as _base_model,
    project_name,
    seed,
    train as _base_train,
)
from deepspec.utils.constant import BASE_CKPT_DIR, BASE_TB_DIR

exp_name = "mtp_path2_full_mxfp4_block8_dsv41_1214"

model = {
    **_base_model,
    "block_size": 8,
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
