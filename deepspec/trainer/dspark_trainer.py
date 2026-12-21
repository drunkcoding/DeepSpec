"""DeepSpec FSDP Trainers for DSpark (Qwen3, Gemma4, and DeepSeek-V4.1-Flash-1214 Bundled `mtp.0..2`)."""

from __future__ import annotations

import json
import os
import pathlib
from typing import Any

import torch
import torch.distributed as dist
from safetensors.torch import save_file
from transformers import AutoConfig, AutoTokenizer

from deepspec.data import CacheCollator, CacheDataset, validate_train_cache
from deepspec.data.online_tap_dataset import OnlineTapDataset
from deepspec.modeling.dspark.deepseek_v41 import (
    DeepSeekV41DSparkConfig,
    DeepSeekV41DSparkModel,
    build_draft_config as build_deepseek_v41_draft_config,
    distill_moe_sidecar_into_dense_model,
)
from deepspec.modeling.dspark.gemma4 import Gemma4DSparkModel
from deepspec.modeling.dspark.gemma4.config import (
    build_draft_config as build_gemma4_draft_config,
)
from deepspec.modeling.dspark.loss import compute_dspark_loss
from deepspec.modeling.dspark.qwen3 import Qwen3DSparkModel
from deepspec.modeling.dspark.qwen3.config import (
    build_draft_config as build_qwen3_draft_config,
)
from deepspec.trainer.base_trainer import BaseTrainer, _compute_training_schedule
from deepspec.trainer.ckpt_manager import (
    _full_model_state_dict,
    discover_latest_checkpoint,
    load_resume_draft_model,
    load_training_state,
)
from deepspec.trainer.dflash2_trainer import load_target_embed_and_head_fast
from deepspec.utils import (
    BF16Optimizer,
    ensure_dir,
    init_dist,
    is_global_main_process,
    print_on_global_main,
    print_on_local_main,
)
import deepspec.utils.training_logger as training_logger
from deepspec.utils.hfai_suspend import SuspendController


def _is_f32_mtp_key(key: str) -> bool:
    return (
        ".hc_attn." in key
        or ".hc_ffn." in key
        or key.endswith((".attn_sink", ".gate.bias", ".gate.bias_vl"))
    )


class Qwen3DSparkTrainer(BaseTrainer):
    data_collator_cls = CacheCollator

    def _build_draft_model(self, *, target_config, model_args):
        draft_config = build_qwen3_draft_config(
            target_config=target_config,
            model_args=model_args,
        )
        return Qwen3DSparkModel(draft_config)

    def run_batch(self, batch):
        outputs = self.model(
            input_ids=batch["input_ids"],
            target_hidden_states=batch["target_hidden_states"],
            loss_mask=batch["loss_mask"],
            target_last_hidden_states=batch["target_last_hidden_states"],
        )
        loss = compute_dspark_loss(
            outputs=outputs,
            loss_decay_gamma=self.args.model.loss_decay_gamma,
            ce_loss_alpha=float(self.args.model.ce_loss_alpha),
            l1_loss_alpha=float(self.args.model.l1_loss_alpha),
            confidence_head_alpha=float(self.args.model.confidence_head_alpha),
        )
        return loss


class Gemma4DSparkTrainer(Qwen3DSparkTrainer):
    def _build_draft_model(self, *, target_config, model_args):
        draft_config = build_gemma4_draft_config(
            target_config=target_config,
            model_args=model_args,
        )
        return Gemma4DSparkModel(draft_config)


def export_serving_dspark_checkpoint(
    *,
    fsdp_model,
    draft_model: DeepSeekV41DSparkModel,
    checkpoint_dir: str,
    target_revision_tag: str = "deepseek-v4.1-flash-1214",
    mtp_finetune_mode: str = "full",
) -> str | None:
    """
    Export a standalone `DeepSeekV41DSparkModel` sidecar checkpoint under
    `<checkpoint_dir>/serving_dspark/` (stripping frozen `embed_tokens` and `lm_head`,
    while keeping `hc_*`, `attn_sink`, and `gate.bias*` in exact `float32` so Path 1 &
    Path 2 shard repackers write bit-compatible `model-00043..00046-of-00048.safetensors`).
    """
    full_sd = _full_model_state_dict(fsdp_model)
    if not is_global_main_process():
        return None

    serving_dir = pathlib.Path(checkpoint_dir) / "serving_dspark"
    serving_dir.mkdir(parents=True, exist_ok=True)

    clean_sd: dict[str, torch.Tensor] = {}
    for key, val in full_sd.items():
        k = key[len("_orig_mod.") :] if key.startswith("_orig_mod.") else key
        if k.startswith(("embed_tokens.", "lm_head.", "rotary_emb.")):
            continue
        target_dt = torch.float32 if _is_f32_mtp_key(k) else torch.bfloat16
        clean_sd[k] = val.detach().to(device="cpu", dtype=target_dt).contiguous()

    save_file(
        clean_sd,
        str(serving_dir / "model.safetensors"),
        metadata={
            "format": "pt",
            "producer": "deepspec_dspark_deepseek_v41_mtp512",
            "mtp_finetune_mode": str(mtp_finetune_mode),
            "dspark_block_size": str(draft_model.config.block_size),
            "target_revision_lock": str(target_revision_tag),
        },
    )

    cfg_dict: dict[str, Any] = draft_model.config.to_dict()
    cfg_dict.update(
        {
            "architectures": ["DeepSeekV41DSparkModel"],
            "model_type": "deepseek_v41_dspark",
            "has_embed_tokens": False,
            "tie_word_embeddings": False,
            "torch_dtype": "bfloat16",
            "mtp_finetune_mode": str(mtp_finetune_mode),
            "target_revision_lock": str(target_revision_tag),
        }
    )
    cfg_dict.pop("_attn_implementation", None)
    cfg_dict.pop("_attn_implementation_autoset", None)
    (serving_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2) + "\n")
    print_on_global_main(
        f"Exported {len(clean_sd)}-tensor DeepSeek-V4.1-Flash-1214 MTP/DSpark sidecar "
        f"(mode={mtp_finetune_mode}, block_size={draft_model.config.block_size}) to {serving_dir}"
    )
    return str(serving_dir)


class DeepSeekV41DSparkTrainer(BaseTrainer):
    """
    Native DeepSpec FSDP trainer for `DeepSeek-V4.1-Flash-1214` Bundled `mtp.0..2` (`512`-row KV ABI):
    - Supports BOTH separate MTP fine-tuning paths:
      1) **Path 1 (`model.mtp_finetune_mode = "frozen_experts"`)**: freezes all `3 x 128` routed
         experts so `path1_frozen_expert_mtp.py export-overlay` copies original `I8 + E8M0` MXFP4
         expert nibbles bit-for-bit (`max|delta| = 0`) and updates only dense/mHC/router/head tensors.
      2) **Path 2 (`model.mtp_finetune_mode = "full"`)**: trains all `14.06B` sidecar parameters
         including routed experts, paired with `path2_full_mxfp4_mtp.py` (`qat-mxfp4` + `export-full-shards`).
    - Supports horizon extension (`block_size = 5 -> 8`, i.e., `6 -> 9` verify rows) with zero tensor
      shape changes.
    """

    data_collator_cls = CacheCollator

    def __init__(self, local_rank: int, args):
        self.args = args
        self.device, self.global_rank, self.world_size = init_dist(local_rank)
        precision_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
        self.precision_dtype = precision_map[self.args.train.precision]
        self.checkpoint_dir_root = self.args.logging.checkpoint_dir
        self.resume_checkpoint_dir = discover_latest_checkpoint(self.checkpoint_dir_root)
        self.suspend_controller = SuspendController(device=self.device)
        self.next_micro_step = 0

        if is_global_main_process():
            ensure_dir(self.checkpoint_dir_root)
        training_logger.init(
            logging_steps=int(self.args.logging.logging_steps),
            tensorboard_dir=self.args.logging.tensorboard_dir,
        )

        self.draft_model, self.tokenizer = self.build_models()
        if self.resume_checkpoint_dir is not None:
            self.draft_model = load_resume_draft_model(
                resume_checkpoint_dir=self.resume_checkpoint_dir,
                draft_model=self.draft_model,
                device=self.device,
                precision_dtype=self.precision_dtype,
                global_rank=self.global_rank,
            )

        self.model = self.draft_model
        if self.args.train.torch_compile:
            print_on_local_main("Compiling DeepSeekV41DSparkModel with torch.compile(dynamic=True)...")
            self.model = torch.compile(self.model, dynamic=True)
        self.model = self._wrap_with_fsdp(self.model)

        self.train_dataset = self._build_dataset()

        (
            self.gradient_accumulation_steps,
            self.samples_per_epoch,
            self.per_rank_samples_per_epoch,
            self.micro_batches_per_epoch,
            self.steps_per_epoch,
            self.max_train_steps,
            self.args.train.num_train_epochs,
        ) = _compute_training_schedule(
            world_size=self.world_size,
            dataset_size=len(self.train_dataset),
            local_batch_size=int(self.args.train.local_batch_size),
            global_batch_size=int(self.args.train.global_batch_size),
            num_train_epochs=int(self.args.train.num_train_epochs),
            max_train_steps=self.args.train.max_train_steps,
        )

        self.optimizer = BF16Optimizer(
            self.draft_model,
            lr=float(self.args.train.lr),
            total_steps=self.max_train_steps,
            warmup_ratio=float(self.args.train.warmup_ratio),
            weight_decay=float(self.args.train.weight_decay),
        )
        if self.resume_checkpoint_dir is not None:
            resume_state = load_training_state(
                resume_checkpoint_dir=self.resume_checkpoint_dir,
                optimizer=self.optimizer,
                global_rank=self.global_rank,
                world_size=self.world_size,
                local_batch_size=int(self.args.train.local_batch_size),
                gradient_accumulation_steps=self.gradient_accumulation_steps,
                micro_batches_per_epoch=self.micro_batches_per_epoch,
            )
            self.next_micro_step = resume_state.next_micro_step
        else:
            print_on_local_main("Initialized DeepSeekV41DSparkTrainer.")
        self.info_board()

    def _build_dataset(self):
        data_args = self.args.data
        online_train_jsonl = data_args.get("train_jsonl_path")
        target_cache_path = data_args.get("target_cache_path")
        if target_cache_path:
            print_on_local_main(f"Loading offline/rolling-shard CacheDataset from {target_cache_path}...")
            ds = CacheDataset(cache_dir=target_cache_path)
            validate_train_cache(
                train_dataset=ds,
                draft_model=self.draft_model,
                target_model_name_or_path=self.args.model.target_model_name_or_path,
            )
            return ds

        if online_train_jsonl:
            print_on_local_main(
                f"Using zero-disk OnlineTapDataset streaming from "
                f"{data_args.get('online_tap_host', '127.0.0.1')}:{data_args.get('online_tap_port', 18200)}"
            )
            return OnlineTapDataset(
                data_paths=online_train_jsonl,
                tokenizer=self.tokenizer,
                chat_template=str(data_args.chat_template),
                max_length=int(data_args.max_length),
                target_layer_ids=list(self.draft_model.target_layer_ids),
                tap_server_host=str(data_args.get("online_tap_host", "127.0.0.1")),
                tap_server_port=int(data_args.get("online_tap_port", 18200)),
                tap_server_scheme=str(data_args.get("online_tap_scheme", "http")),
                train_only_last_turn=bool(data_args.get("train_only_last_turn", True)),
                min_loss_tokens=int(data_args.get("min_loss_tokens", 8)),
            )

        raise ValueError(
            "Either `data.target_cache_path` (rolling-shard CacheDataset) or "
            "`data.train_jsonl_path` (zero-disk OnlineTapDataset) must be set."
        )

    def _materialize_rank0_moe_to_dense_warmstart(
        self,
        *,
        draft_config: DeepSeekV41DSparkConfig,
        moe_sidecar_path: str,
        cache_out_dir: str,
        model_args,
    ) -> str:
        if is_global_main_process():
            print_on_global_main(
                f"Rank-0 Warm-Start Distillation: converting MoE-128 sidecar `{moe_sidecar_path}` "
                f"-> Dense-MLA (`{cache_out_dir}`, method={model_args.get('distill_method', 'svd_hybrid')})..."
            )
            dense_tmp = DeepSeekV41DSparkModel(draft_config).to(dtype=self.precision_dtype)
            report = distill_moe_sidecar_into_dense_model(
                dense_model=dense_tmp,
                moe_sidecar_path=moe_sidecar_path,
                method=str(model_args.get("distill_method", "svd_hybrid")),
                num_calib_samples=int(model_args.get("distill_calib_samples", 4096)),
                num_val_samples=int(model_args.get("distill_val_samples", 1024)),
                ridge_lambda_rel=float(model_args.get("distill_ridge_lambda", 0.05)),
                collinear_cosine=float(model_args.get("distill_collinear_cosine", 0.85)),
                device=self.device,
                seed=int(self.args.seed),
            )
            out_p = pathlib.Path(cache_out_dir)
            out_p.mkdir(parents=True, exist_ok=True)
            clean_sd = {
                k: v.detach().to(
                    device="cpu",
                    dtype=(torch.float32 if _is_f32_mtp_key(k) else torch.bfloat16),
                ).contiguous()
                for k, v in dense_tmp.state_dict().items()
                if not k.startswith(("embed_tokens.", "lm_head.", "rotary_emb."))
            }
            save_file(
                clean_sd,
                str(out_p / "model.safetensors"),
                metadata={
                    "format": "pt",
                    "producer": "deepspec_rank0_moe_to_dense_warmstart",
                    "target_revision_lock": "deepseek-v4.1-flash-1214",
                },
            )
            cfg_dict = draft_config.to_dict()
            cfg_dict.update(
                {
                    "architectures": ["DeepSeekV41DSparkModel"],
                    "model_type": "deepseek_v41_dspark",
                    "has_embed_tokens": False,
                    "tie_word_embeddings": False,
                    "torch_dtype": "bfloat16",
                }
            )
            cfg_dict.pop("_attn_implementation", None)
            (out_p / "config.json").write_text(json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8")
            (out_p / "distillation_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            del dense_tmp, clean_sd
            print_on_global_main(f"Completed rank-0 MoE -> Dense-MLA warm-start distillation at `{out_p}`.")

        if dist.is_initialized():
            dist.barrier()
        return cache_out_dir

    def _build_draft_model(self, *, target_config, model_args) -> DeepSeekV41DSparkModel:
        draft_config: DeepSeekV41DSparkConfig = build_deepseek_v41_draft_config(
            target_config=target_config,
            model_args=model_args,
        )
        pretrained_path = model_args.get("pretrained_draft_path")
        distill_moe_src = model_args.get("distill_from_moe_sidecar_path")

        has_pretrained_on_disk = bool(
            pretrained_path
            and (
                os.path.exists(os.path.join(str(pretrained_path), "model.safetensors"))
                or (not os.path.isdir(str(pretrained_path)) and not str(pretrained_path).startswith(("./", "../", "/")))
            )
        )

        if (
            not has_pretrained_on_disk
            and self.resume_checkpoint_dir is None
            and draft_config.ffn_type == "dense"
            and distill_moe_src
            and os.path.exists(os.path.join(str(distill_moe_src), "model.safetensors"))
        ):
            cache_dest = str(
                pretrained_path
                or os.path.join(self.checkpoint_dir_root, "warmstart_distilled_dense_mla")
            )
            pretrained_path = self._materialize_rank0_moe_to_dense_warmstart(
                draft_config=draft_config,
                moe_sidecar_path=str(distill_moe_src),
                cache_out_dir=cache_dest,
                model_args=model_args,
            )
            has_pretrained_on_disk = True

        if pretrained_path and has_pretrained_on_disk:
            print_on_local_main(f"Warm-starting DeepSeekV41DSparkModel from `{pretrained_path}`...")
            draft_model = DeepSeekV41DSparkModel.from_pretrained(
                pretrained_path,
                config=draft_config,
                dtype=self.precision_dtype,
                ignore_mismatched_sizes=bool(model_args.get("ignore_mismatched_sizes", False)),
            )
        else:
            draft_model = DeepSeekV41DSparkModel(draft_config)

        mtp_mode = str(model_args.get("mtp_finetune_mode", "full")).lower()
        if mtp_mode == "frozen_experts" or bool(model_args.get("freeze_experts_for_colocated", False)):
            print_on_local_main(
                "Path 1 (`frozen_experts` MTP mode): freezing all 3x128 routed MoE experts; "
                "training main_proj + 512-row MLA + 4-stream mHC + router + shared_experts + MarkovHead + ConfidenceHead..."
            )
            for name, param in draft_model.named_parameters():
                if ".experts." in name:
                    param.requires_grad_(False)
        elif mtp_mode == "heads_only" or bool(model_args.get("freeze_backbone_for_ablation", False)):
            print_on_local_main(
                "Head-only ablation mode: freezing trunk; training only MarkovHead & ConfidenceHead..."
            )
            for name, param in draft_model.named_parameters():
                is_head = name.startswith(("markov_head.", "confidence_head."))
                param.requires_grad_(is_head)
        elif mtp_mode == "full":
            print_on_local_main(
                "Path 2 (`full` MTP mode): training all 3-stage MTP parameters including 3x128 routed experts..."
            )
        else:
            raise ValueError(
                f"Unsupported mtp_finetune_mode={mtp_mode!r} (expected 'frozen_experts', 'full', or 'heads_only')"
            )
        return draft_model

    def build_models(self):
        model_args = self.args.model
        tokenizer_repo = model_args.get("tokenizer_name_or_path") or model_args.target_model_name_or_path
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_repo, trust_remote_code=True)
        try:
            target_config = AutoConfig.from_pretrained(tokenizer_repo, trust_remote_code=True)
        except Exception:
            target_config = None

        draft_model = self._build_draft_model(
            target_config=target_config,
            model_args=model_args,
        ).to(device=self.device, dtype=self.precision_dtype)

        # Keep mHC & attention sink parameters in FP32 (`use_orig_params=True` FSDP supports mixed param dtypes)
        for name, param in draft_model.named_parameters():
            if _is_f32_mtp_key(name):
                param.data = param.data.float()

        emb_source = model_args.get("embed_head_source_path") or tokenizer_repo
        emb_w, head_w = load_target_embed_and_head_fast(emb_source, self.precision_dtype)
        draft_model.initialize_embeddings_and_head(
            embed_tokens=emb_w.to(self.device),
            lm_head=head_w.to(self.device),
            freeze=True,
        )
        del emb_w, head_w
        return draft_model, tokenizer

    def save_and_eval_checkpoint(self):
        checkpoint_dir = super().save_and_eval_checkpoint()
        if bool(self.args.model.get("export_serving_checkpoint", True)):
            export_serving_dspark_checkpoint(
                fsdp_model=self.model,
                draft_model=self.draft_model,
                checkpoint_dir=checkpoint_dir,
                target_revision_tag=str(
                    self.args.model.get("target_revision_lock", "deepseek-v4.1-flash-1214")
                ),
                mtp_finetune_mode=str(self.args.model.get("mtp_finetune_mode", "full")),
            )
            dist.barrier()
        return checkpoint_dir

    def run_batch(self, batch):
        outputs = self.model(
            input_ids=batch["input_ids"],
            target_hidden_states=batch["target_hidden_states"],
            loss_mask=batch["loss_mask"],
            target_last_hidden_states=batch.get("target_last_hidden_states"),
        )
        return compute_dspark_loss(
            outputs=outputs,
            loss_decay_gamma=self.args.model.loss_decay_gamma,
            ce_loss_alpha=float(self.args.model.ce_loss_alpha),
            l1_loss_alpha=float(self.args.model.l1_loss_alpha),
            confidence_head_alpha=float(self.args.model.confidence_head_alpha),
        )


__all__ = [
    "DeepSeekV41DSparkTrainer",
    "Gemma4DSparkTrainer",
    "Qwen3DSparkTrainer",
    "export_serving_dspark_checkpoint",
]
