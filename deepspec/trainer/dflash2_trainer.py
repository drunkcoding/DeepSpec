"""Native DeepSpec FSDP trainer for DFlash2 (supports offline CacheDataset & zero-disk OnlineTapDataset)."""

from __future__ import annotations

import json
import os
import pathlib
from typing import Any

import torch
import torch.distributed as dist
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from deepspec.data import CacheCollator, CacheDataset, validate_train_cache
from deepspec.data.online_tap_dataset import OnlineTapDataset
from deepspec.modeling.dflash2 import (
    Qwen3DFlash2Model,
    build_dflash2_draft_config,
    compute_dflash2_loss,
    compute_selector_alpha_schedule,
)
from deepspec.trainer.base_trainer import BaseTrainer, _compute_training_schedule
from deepspec.trainer.ckpt_manager import (
    _full_model_state_dict,
    discover_latest_checkpoint,
    load_resume_draft_model,
    load_training_state,
)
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


def _resolve_hf_or_local_file(repo_or_dir: str, filename: str) -> str | None:
    local_candidate = os.path.join(repo_or_dir, filename)
    if os.path.exists(local_candidate):
        return local_candidate
    if os.path.isdir(repo_or_dir):
        return None
    try:
        from huggingface_hub import hf_hub_download

        return hf_hub_download(repo_id=repo_or_dir, filename=filename)
    except Exception:
        return None


def load_target_embed_and_head_fast(
    target_model_name_or_path: str,
    precision_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Stream ONLY `embed_tokens.weight` and `lm_head.weight` (~2.03 GB BF16 on Qwen4-35B-A3B)
    directly from safetensors shards without loading the 106 GiB 35B+20B-PLE model on every FSDP rank!
    """
    embed_keys = (
        "embed.weight",
        "model.embed_tokens.weight",
        "language_model.model.embed_tokens.weight",
        "model.language_model.embed_tokens.weight",
        "embed_tokens.weight",
    )
    head_keys = (
        "head.weight",
        "lm_head.weight",
        "language_model.lm_head.weight",
    )
    native_embed_key = "embed.weight"
    native_head_key = "head.weight"

    index_file = _resolve_hf_or_local_file(target_model_name_or_path, "model.safetensors.index.json")
    single_file = None if index_file else _resolve_hf_or_local_file(target_model_name_or_path, "model.safetensors")

    embed_tensor: torch.Tensor | None = None
    head_tensor: torch.Tensor | None = None
    available_keys: set[str] = set()

    if index_file is not None:
        with open(index_file, "r", encoding="utf-8") as f:
            weight_map: dict[str, str] = json.load(f)["weight_map"]
        available_keys = set(weight_map)
        has_native_embed = native_embed_key in weight_map
        has_native_head = native_head_key in weight_map
        if has_native_embed != has_native_head:
            raise ValueError(
                f"Native 1214 target checkpoint must provide both `{native_embed_key}` and "
                f"`{native_head_key}` (found embed={has_native_embed}, head={has_native_head})."
            )
        for k in embed_keys:
            if k in weight_map:
                shard_path = _resolve_hf_or_local_file(target_model_name_or_path, weight_map[k])
                if shard_path:
                    with safe_open(shard_path, framework="pt", device="cpu") as sf:
                        embed_tensor = sf.get_tensor(k).to(dtype=precision_dtype)
                    break
        for k in head_keys:
            if k in weight_map:
                shard_path = _resolve_hf_or_local_file(target_model_name_or_path, weight_map[k])
                if shard_path:
                    with safe_open(shard_path, framework="pt", device="cpu") as sf:
                        head_tensor = sf.get_tensor(k).to(dtype=precision_dtype)
                    break
    elif single_file is not None:
        with safe_open(single_file, framework="pt", device="cpu") as sf:
            available_keys = set(sf.keys())
            has_native_embed = native_embed_key in available_keys
            has_native_head = native_head_key in available_keys
            if has_native_embed != has_native_head:
                raise ValueError(
                    f"Native 1214 target checkpoint must provide both `{native_embed_key}` and "
                    f"`{native_head_key}` (found embed={has_native_embed}, head={has_native_head})."
                )
            for k in embed_keys:
                if k in available_keys:
                    embed_tensor = sf.get_tensor(k).to(dtype=precision_dtype)
                    break
            for k in head_keys:
                if k in available_keys:
                    head_tensor = sf.get_tensor(k).to(dtype=precision_dtype)
                    break

    native_keys_present = native_embed_key in available_keys or native_head_key in available_keys
    if native_keys_present and (embed_tensor is None or head_tensor is None):
        raise ValueError(
            "Failed to load both native 1214 `embed.weight` and `head.weight` tensors; "
            "refusing tied/fallback embeddings."
        )

    if embed_tensor is not None and head_tensor is None:
        # Tied word embeddings fallback for legacy Qwen checkpoints
        head_tensor = embed_tensor.clone()

    if embed_tensor is not None and head_tensor is not None:
        return embed_tensor, head_tensor

    # Fallback for non-safetensors checkpoints
    target_model = AutoModelForCausalLM.from_pretrained(
        target_model_name_or_path,
        dtype=precision_dtype,
        trust_remote_code=True,
    ).to("cpu").eval()
    emb = target_model.get_input_embeddings().weight.detach().to(precision_dtype).clone()
    head = target_model.get_output_embeddings().weight.detach().to(precision_dtype).clone()
    del target_model
    return emb, head


def export_serving_dflash2_checkpoint(
    *,
    fsdp_model,
    draft_model: Qwen3DFlash2Model,
    checkpoint_dir: str,
) -> str | None:
    """
    Export an SGLang / vLLM / RadixArk-compatible 81-tensor serving checkpoint under
    `<checkpoint_dir>/serving_dflash2/` (stripping `embed_tokens` & `lm_head` and
    normalizing `candidate_selector.*_codebook` keys).
    """
    full_sd = _full_model_state_dict(fsdp_model)
    if not is_global_main_process():
        return None

    serving_dir = pathlib.Path(checkpoint_dir) / "serving_dflash2"
    serving_dir.mkdir(parents=True, exist_ok=True)

    clean_sd: dict[str, torch.Tensor] = {}
    for key, val in full_sd.items():
        k = key[len("_orig_mod.") :] if key.startswith("_orig_mod.") else key
        if k.startswith(("embed_tokens.", "lm_head.", "rotary_emb.")):
            continue
        if k in (
            "candidate_selector.predecessor_codebook.weight",
            "candidate_selector.successor_codebook.weight",
        ):
            k = k[: -len(".weight")]
        clean_sd[k] = val.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()

    save_file(
        clean_sd,
        str(serving_dir / "model.safetensors"),
        metadata={"format": "pt", "producer": "deepspec_dflash2"},
    )

    cfg_dict: dict[str, Any] = draft_model.config.to_dict()
    cfg_dict.update(
        {
            "architectures": ["DFlash2DraftModel"],
            "has_embed_tokens": False,
            "tie_word_embeddings": False,
            "draft_vocab_size": int(draft_model.config.vocab_size),
            "torch_dtype": "bfloat16",
        }
    )
    cfg_dict.pop("_attn_implementation", None)
    cfg_dict.pop("_attn_implementation_autoset", None)
    (serving_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2) + "\n")
    print_on_global_main(
        f"Exported clean {len(clean_sd)}-tensor SGLang/vLLM DFlash2 serving checkpoint to {serving_dir}"
    )
    return str(serving_dir)


class Qwen3DFlash2Trainer(BaseTrainer):
    """
    DeepSpec FSDP trainer for Qwen3/Qwen4 DFlash2 supporting:
    - Offline `CacheDataset` OR zero-disk `OnlineTapDataset` (`data.online_tap_port`)
    - Fast 2 GB safetensors streaming of frozen target `embed_tokens` + `lm_head`
    - Warm-starting from `RadixArk/Qwen4-35B-A3B-Dflash2` (`model.pretrained_draft_path`)
    - SpecForge-style selector warmup/ramp + DeepSpec exact rejection-sampling L1 & `tau_probabilistic`
    - Automatic 81-tensor `serving_dflash2/` export on every checkpoint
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
            print_on_local_main("Compiling Qwen3DFlash2Model with torch.compile(dynamic=True)...")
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
            print_on_local_main("Initialized Qwen3DFlash2Trainer.")
        self.info_board()

    def _build_dataset(self):
        data_args = self.args.data
        online_train_jsonl = data_args.get("train_jsonl_path")
        if online_train_jsonl:
            print_on_local_main(
                f"Using zero-disk OnlineTapDataset streaming from "
                f"{data_args.get('online_tap_host', '127.0.0.1')}:{data_args.get('online_tap_port', 18100)}"
            )
            return OnlineTapDataset(
                data_paths=online_train_jsonl,
                tokenizer=self.tokenizer,
                chat_template=str(data_args.chat_template),
                max_length=int(data_args.max_length),
                target_layer_ids=list(self.draft_model.target_layer_ids),
                tap_server_host=str(data_args.get("online_tap_host", "127.0.0.1")),
                tap_server_port=int(data_args.get("online_tap_port", 18100)),
                tap_server_scheme=str(data_args.get("online_tap_scheme", "http")),
                train_only_last_turn=bool(data_args.get("train_only_last_turn", True)),
                min_loss_tokens=int(data_args.get("min_loss_tokens", 8)),
            )

        ds = CacheDataset(cache_dir=data_args.target_cache_path)
        validate_train_cache(
            train_dataset=ds,
            draft_model=self.draft_model,
            target_model_name_or_path=self.args.model.target_model_name_or_path,
        )
        return ds

    def _build_draft_model(self, *, target_config, model_args) -> Qwen3DFlash2Model:
        draft_config = build_dflash2_draft_config(
            target_config=target_config,
            model_args=model_args,
        )
        pretrained_path = model_args.get("pretrained_draft_path")
        if pretrained_path:
            print_on_local_main(f"Warm-starting Qwen3DFlash2Model trunk from `{pretrained_path}`...")
            draft_model = Qwen3DFlash2Model.from_pretrained(
                pretrained_path,
                config=draft_config,
                dtype=self.precision_dtype,
                ignore_mismatched_sizes=False,
            )
            # Ensure newly added residual RNN projection stays exact 0 at step 0 on warm-start
            draft_model.candidate_selector.reset_hybrid_parameters()
        else:
            draft_model = Qwen3DFlash2Model(draft_config)

        if bool(model_args.get("freeze_backbone_for_ablation", False)):
            print_on_local_main(
                "Freezing DFlash2 backbone + unary projection; training only RNNTopKSelector & ConfidenceHead..."
            )
            for name, param in draft_model.named_parameters():
                is_hybrid_head = name.startswith(
                    (
                        "candidate_selector.joint_proj.",
                        "candidate_selector.rnn_out_proj.",
                        "confidence_head.",
                    )
                )
                param.requires_grad_(is_hybrid_head)
        return draft_model

    def build_models(self):
        model_args = self.args.model
        tokenizer_repo = model_args.get("tokenizer_name_or_path") or model_args.target_model_name_or_path
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_repo, trust_remote_code=True)
        target_config = AutoConfig.from_pretrained(tokenizer_repo, trust_remote_code=True)

        draft_model = self._build_draft_model(
            target_config=target_config,
            model_args=model_args,
        ).to(device=self.device, dtype=self.precision_dtype)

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
            export_serving_dflash2_checkpoint(
                fsdp_model=self.model,
                draft_model=self.draft_model,
                checkpoint_dir=checkpoint_dir,
            )
            dist.barrier()
        return checkpoint_dir

    def run_batch(self, batch):
        m_args = self.args.model
        stop_grad = bool(m_args.get("selector_stop_gradient", False))
        outputs = self.model(
            input_ids=batch["input_ids"],
            target_hidden_states=batch["target_hidden_states"],
            loss_mask=batch["loss_mask"],
            target_last_hidden_states=batch.get("target_last_hidden_states"),
            selector_stop_gradient=stop_grad,
        )
        eff_sel_alpha = compute_selector_alpha_schedule(
            base_alpha=float(m_args.get("selector_loss_alpha", 1.0)),
            global_step=self.global_step,
            max_train_steps=self.max_train_steps,
            warmup_ratio=float(m_args.get("selector_warmup_ratio", 0.0005)),
            ramp_ratio=float(m_args.get("selector_ramp_ratio", 0.0005)),
        )
        return compute_dflash2_loss(
            outputs=outputs,
            loss_decay_gamma=m_args.get("loss_decay_gamma", 4.0),
            ce_loss_alpha=float(m_args.get("ce_loss_alpha", 1.0)),
            l1_loss_alpha=float(m_args.get("l1_loss_alpha", 0.0)),
            selector_loss_alpha=float(m_args.get("selector_loss_alpha", 1.0)),
            selector_miss_policy=str(m_args.get("selector_miss_policy", "strict")),
            confidence_head_alpha=float(m_args.get("confidence_head_alpha", 0.0)),
            effective_selector_alpha=eff_sel_alpha,
        )


__all__ = [
    "Qwen3DFlash2Trainer",
    "export_serving_dflash2_checkpoint",
    "load_target_embed_and_head_fast",
]
