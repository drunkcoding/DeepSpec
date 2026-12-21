#!/usr/bin/env python3
"""
PATH 2 — Full `mtp.0..2` All-Parameter Fine-Tuning, Mixed `MXFP4 + MXFP8` QAT-LoRA & Full Shard Repacker.

Separate implementation path for **Full `14.06B`-Parameter `mtp.0..2` Fine-Tuning**:
1. `qat-mxfp4`: wraps ALL `1,152` routed expert projections (`layers.*.ffn.experts.*.{w1,w3,w2}`)
   in `1x32` `MXFP4` (`E2M1 + UE8M0` power-of-two scale) STE QAT-LoRA AND wraps ALL `28` dense/shared
   FP8 projections (`main_proj`, `layers.*.attn.{wq_a,wq_b,wkv[512],wo_a,wo_b}`,
   `layers.*.ffn.shared_experts.{w1,w3,w2}`) in `32x32` `MXFP8` (`E4M3 + UE8M0`) STE QAT-LoRA for
   1-epoch quantization-aware recovery on `TargetCache`.
2. `export-full-shards`: packs ALL `1,152` fine-tuned routed expert tensors into exact DeepSeek
   `convert.py` `I8` (`low nibble = even`, `sign bit 3`, `[2304, 2560]` / `[5120, 1152]`) + `UE8M0`
   `[N, K//32]` `.scale` tensors alongside `32x32` `UE8M0` FP8 dense blocks, writing complete
   `model-00044..00046-of-00048.safetensors` + updated `config.json` (`dspark_block_size = 5` or `8`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import random
import re
import shutil
import sys
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from safetensors import safe_open
from safetensors.torch import save_file

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from deepspec.modeling.dspark.deepseek_v41 import (  # noqa: E402
    DeepSeekV41DSparkConfig,
    DeepSeekV41DSparkModel,
)
from deepspec.modeling.dspark.loss import compute_dspark_loss  # noqa: E402
from extract_bundled_dspark_1214 import (  # noqa: E402
    MXFP4_E2M1_LUT,
    SCALE_SUFFIXES,
    _resolve_file,
    find_companion_scale_key,
    map_source_key_to_deepspec,
    quantize_fp8_block32_ue8m0,
    quantize_mxfp4_block32_ue8m0_i8,
    scale_bytes_like_original,
    verify_1214_revision_lock,
)
from path1_frozen_expert_mtp import (  # noqa: E402
    is_routed_expert_mtp_key,
    update_target_config_block_size,
)


ROUTED_EXPERT_LINEAR_RE = re.compile(r"^layers\.[0-2]\.ffn\.experts\.\d+\.(?:w1|w2|w3)$")
DENSE_MXFP8_LINEAR_RE = re.compile(
    r"^(?:main_proj|"
    r"layers\.[0-2]\.attn\.(?:wq_a|wq_b|wkv|wo_a|wo_b)|"
    r"layers\.[0-2]\.ffn\.shared_experts\.(?:w1|w2|w3))$"
)


def mxfp4_1x32_ue8m0_ste(w: torch.Tensor) -> torch.Tensor:
    """Exact `1x32` `E2M1 + UE8M0` power-of-two scale straight-through estimator."""
    orig_dtype = w.dtype
    n_rows, k_cols = w.shape
    if k_cols % 32 != 0:
        return w
    with torch.no_grad():
        wf = w.float().view(n_rows, k_cols // 32, 32)
        amax = wf.abs().amax(dim=-1, keepdim=True).clamp_min(2.0**-126)
        exp = torch.ceil(torch.log2(amax / 6.0)).clamp(-127.0, 127.0)
        scale = torch.pow(2.0, exp)
        scaled = (wf / scale).clamp(-6.0, 6.0)
        grid = MXFP4_E2M1_LUT.to(w.device)
        idx = torch.argmin((scaled.abs().unsqueeze(-1) - grid).abs(), dim=-1)
        dq = (torch.sign(scaled) * grid[idx] * scale).reshape(n_rows, k_cols).to(orig_dtype)
    return w + (dq - w).detach()


def mxfp8_32x32_ue8m0_ste(w: torch.Tensor) -> torch.Tensor:
    """Exact `32x32` `E4M3 + UE8M0` power-of-two block scale straight-through estimator."""
    orig_dtype = w.dtype
    n_rows, k_cols = w.shape
    if n_rows % 32 != 0 or k_cols % 32 != 0:
        return w
    with torch.no_grad():
        wf = w.float().view(n_rows // 32, 32, k_cols // 32, 32)
        amax = wf.abs().amax(dim=(1, 3), keepdim=True).clamp_min(2.0**-126)
        exp = torch.ceil(torch.log2(amax / 448.0)).clamp(-127.0, 127.0)
        scale = torch.pow(2.0, exp)
        scaled = (wf / scale).clamp(-448.0, 448.0)
        if hasattr(torch, "float8_e4m3fn"):
            scaled = scaled.to(torch.float8_e4m3fn).float()
        dq = (scaled * scale).reshape(n_rows, k_cols).to(orig_dtype)
    return w + (dq - w).detach()


class MixedMXQATLoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, *, rank: int, alpha: float, quant_kind: str) -> None:
        super().__init__()
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.quant_kind = quant_kind  # "mxfp4" or "mxfp8"
        self.scaling = float(alpha) / float(rank)
        self.base_weight = nn.Parameter(base.weight.detach().clone(), requires_grad=False)
        self.lora_a = nn.Parameter(
            torch.empty((rank, self.in_features), device=base.weight.device, dtype=torch.bfloat16)
        )
        self.lora_b = nn.Parameter(
            torch.zeros((self.out_features, rank), device=base.weight.device, dtype=torch.bfloat16)
        )
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def merged_weight(self) -> torch.Tensor:
        delta = torch.matmul(self.lora_b.float(), self.lora_a.float()) * self.scaling
        return (self.base_weight.float() + delta).to(self.base_weight.dtype)

    @property
    def weight(self) -> torch.Tensor:
        """Differentiable fake-quantized merged weight shared by `forward` and grouped `wo_a`."""
        w_m = self.merged_weight()
        if self.quant_kind == "mxfp4":
            return mxfp4_1x32_ue8m0_ste(w_m)
        return mxfp8_32x32_ue8m0_ste(w_m)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, None)

    @torch.no_grad()
    def to_merged_linear(self) -> nn.Linear:
        lin = nn.Linear(
            self.in_features,
            self.out_features,
            bias=False,
            device=self.base_weight.device,
            dtype=self.base_weight.dtype,
        )
        lin.weight.copy_(self.merged_weight())
        return lin


def inject_path2_mixed_mx_qat_lora(
    model: DeepSeekV41DSparkModel,
    *,
    expert_rank: int = 8,
    dense_rank: int = 16,
) -> dict[str, int]:
    for name, p in model.named_parameters():
        # Keep Markov, Confidence, mHC, and Router weights directly trainable alongside QAT-LoRA adapters
        keep_live = (
            name.startswith(("markov_head.", "confidence_head."))
            or ".hc_attn." in name
            or ".hc_ffn." in name
            or name.endswith((".attn_sink", ".ffn.gate.weight"))
        )
        p.requires_grad_(keep_live)

    n_mxfp4 = 0
    n_mxfp8 = 0
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, nn.Linear):
            continue
        if ROUTED_EXPERT_LINEAR_RE.match(name):
            parent, _, attr = name.rpartition(".")
            target = model.get_submodule(parent) if parent else model
            setattr(
                target,
                attr,
                MixedMXQATLoRALinear(mod, rank=expert_rank, alpha=float(2 * expert_rank), quant_kind="mxfp4"),
            )
            n_mxfp4 += 1
        elif DENSE_MXFP8_LINEAR_RE.match(name):
            parent, _, attr = name.rpartition(".")
            target = model.get_submodule(parent) if parent else model
            setattr(
                target,
                attr,
                MixedMXQATLoRALinear(mod, rank=dense_rank, alpha=float(2 * dense_rank), quant_kind="mxfp8"),
            )
            n_mxfp8 += 1

    if n_mxfp4 + n_mxfp8 == 0:
        raise RuntimeError("Path 2 mixed MX QAT-LoRA injection matched zero linears (empty QAT).")
    return {"mxfp4_expert_linears": n_mxfp4, "mxfp8_dense_linears": n_mxfp8}


def merge_path2_mixed_mx_qat_lora(model: DeepSeekV41DSparkModel) -> int:
    merged = 0
    for name, mod in list(model.named_modules()):
        if isinstance(mod, MixedMXQATLoRALinear):
            parent, _, attr = name.rpartition(".")
            target = model.get_submodule(parent) if parent else model
            setattr(target, attr, mod.to_merged_linear())
            merged += 1
    return merged


def export_path2_full_mxfp4_shards(
    *,
    trained_sidecar_dir: str,
    upstream_1214_dir: str,
    output_model_dir: str,
    block_size: int | None = None,
    symlink_backbone_shards: bool = True,
    allow_unverified_local: bool = False,
) -> dict[str, Any]:
    verify_1214_revision_lock(
        upstream_1214_dir,
        revision=None,
        allow_unverified_local=allow_unverified_local,
    )

    if pathlib.Path(output_model_dir).resolve() == pathlib.Path(upstream_1214_dir).resolve():
        raise RuntimeError(
            f"Refusing to write Path 2 repacked shards into the upstream 1214 directory `{upstream_1214_dir}`"
        )

    sidecar_p = pathlib.Path(trained_sidecar_dir)
    sidecar_cfg = json.loads((sidecar_p / "config.json").read_text(encoding="utf-8"))
    eff_block_size = int(block_size if block_size is not None else sidecar_cfg.get("block_size", 5))

    finetuned_sd: dict[str, torch.Tensor] = {}
    with safe_open(str(sidecar_p / "model.safetensors"), framework="pt", device="cpu") as sf:
        for k in sf.keys():
            finetuned_sd[k] = sf.get_tensor(k)

    index_path = _resolve_file(upstream_1214_dir, "model.safetensors.index.json")
    index_data = json.loads(pathlib.Path(index_path).read_text(encoding="utf-8"))
    weight_map: dict[str, str] = index_data["weight_map"]

    shards_with_mtp: set[str] = set()
    all_shards: set[str] = set()
    for src_k, shard_file in weight_map.items():
        all_shards.add(shard_file)
        if src_k.startswith(("mtp.", "model.mtp.")):
            shards_with_mtp.add(shard_file)

    if not shards_with_mtp:
        raise RuntimeError(f"No `mtp.*` shards found in `{index_path}`")

    out_p = pathlib.Path(output_model_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    mxfp4_packed = 0
    mxfp8_packed = 0
    unquant_written = 0

    for shard_name in sorted(shards_with_mtp):
        src_shard_path = _resolve_file(upstream_1214_dir, shard_name)
        new_shard_sd: dict[str, torch.Tensor] = {}
        handled_scales: set[str] = set()

        with safe_open(src_shard_path, framework="pt", device="cpu") as sf:
            shard_keys = list(sf.keys())
            shard_key_set = set(shard_keys)

            for src_k in shard_keys:
                if src_k in handled_scales:
                    continue
                is_mtp_key = src_k.startswith(("mtp.", "model.mtp."))
                if src_k.endswith(SCALE_SUFFIXES) and is_mtp_key:
                    # MTP companion scales are written together with their parent `.weight`
                    continue
                if not is_mtp_key:
                    # Preserve non-MTP tensors (including any non-MTP scales) sharing this shard untouched
                    new_shard_sd[src_k] = sf.get_tensor(src_k)
                    continue

                dst_k = map_source_key_to_deepspec(src_k)
                if dst_k is None or dst_k not in finetuned_sd:
                    raise KeyError(f"Missing fine-tuned tensor `{dst_k}` for `{src_k}`")

                orig_t = sf.get_tensor(src_k)
                ft_t = finetuned_sd[dst_k]
                if ft_t.is_floating_point() and not torch.isfinite(ft_t).all():
                    raise ValueError(f"Non-finite fine-tuned tensor `{dst_k}` for `{src_k}` in `{sidecar_p}`")
                scale_k = find_companion_scale_key(src_k, shard_key_set)

                if is_routed_expert_mtp_key(src_k) and orig_t.dtype in (torch.int8, torch.uint8) and scale_k is not None:
                    q_i8, sc_u8 = quantize_mxfp4_block32_ue8m0_i8(ft_t.bfloat16())
                    orig_sc = sf.get_tensor(scale_k)
                    new_shard_sd[src_k] = q_i8.view(orig_t.dtype)
                    new_shard_sd[scale_k] = scale_bytes_like_original(sc_u8, orig_sc)
                    handled_scales.add(scale_k)
                    mxfp4_packed += 1
                elif hasattr(torch, "float8_e4m3fn") and orig_t.dtype == torch.float8_e4m3fn and scale_k is not None:
                    q_fp8, sc_u8 = quantize_fp8_block32_ue8m0(ft_t.bfloat16())
                    orig_sc = sf.get_tensor(scale_k)
                    new_shard_sd[src_k] = q_fp8
                    new_shard_sd[scale_k] = scale_bytes_like_original(sc_u8, orig_sc)
                    handled_scales.add(scale_k)
                    mxfp8_packed += 1
                else:
                    new_shard_sd[src_k] = ft_t.to(dtype=orig_t.dtype).contiguous()
                    unquant_written += 1

            if set(new_shard_sd.keys()) != shard_key_set:
                missing = sorted(shard_key_set - set(new_shard_sd.keys()))
                extra = sorted(set(new_shard_sd.keys()) - shard_key_set)
                raise AssertionError(f"Shard `{shard_name}` key parity error: missing={missing[:5]}, extra={extra[:5]}")

        save_file(
            new_shard_sd,
            str(out_p / shard_name),
            metadata={
                "format": "pt",
                "producer": "deepspec_path2_full_mxfp4_mtp_repack",
                "dspark_block_size": str(eff_block_size),
            },
        )

    if mxfp4_packed + mxfp8_packed == 0:
        raise RuntimeError(
            "Path 2 repack updated zero quantized MTP tensors (no updates); refusing to emit a sidecar."
        )

    linked_shards = 0
    if symlink_backbone_shards and os.path.isdir(upstream_1214_dir):
        up_p = pathlib.Path(upstream_1214_dir).resolve()
        for shard_name in sorted(all_shards - shards_with_mtp):
            src_f = up_p / shard_name
            dst_f = out_p / shard_name
            if src_f.exists() and not dst_f.exists():
                os.symlink(src_f, dst_f)
                linked_shards += 1
        for meta_file in up_p.iterdir():
            if meta_file.name.endswith(".safetensors") or meta_file.name == "config.json" or meta_file.is_dir():
                continue
            dst_meta = out_p / meta_file.name
            if not dst_meta.exists():
                shutil.copy2(meta_file, dst_meta)

    try:
        src_cfg_file = _resolve_file(upstream_1214_dir, "config.json")
        patched_cfg = update_target_config_block_size(
            json.loads(pathlib.Path(src_cfg_file).read_text(encoding="utf-8")),
            eff_block_size,
        )
        (out_p / "config.json").write_text(json.dumps(patched_cfg, indent=2) + "\n", encoding="utf-8")
    except FileNotFoundError:
        pass

    (out_p / "model.safetensors.index.json").write_text(json.dumps(index_data, indent=2) + "\n", encoding="utf-8")

    audit = {
        "path": "Path 2 (Full 3x128 Expert Fine-Tuning + MXFP4 I8/UE8M0 & MXFP8 32x32 Repack)",
        "dspark_block_size": eff_block_size,
        "verify_rows_per_step": eff_block_size + 1,
        "required_swa_ring_rows": 128 + eff_block_size,
        "mtp_shards_rewritten": sorted(shards_with_mtp),
        "backbone_shards_symlinked": linked_shards,
        "routed_expert_mxfp4_i8_tensors_repacked": mxfp4_packed,
        "dense_mxfp8_32x32_tensors_repacked": mxfp8_packed,
        "bf16_f32_tensors_written": unquant_written,
        "output_model_dir": str(out_p),
    }
    (out_p / "path2_full_repack_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))
    return audit


def cmd_qat_mxfp4(args: argparse.Namespace) -> None:
    from deepspec.data import CacheDataset
    from deepspec.modeling.dspark.common import build_anchor_candidate_mask
    from deepspec.trainer.dflash2_trainer import load_target_embed_and_head_fast
    from deepspec.trainer.dspark_trainer import _is_f32_mtp_key
    from deepspec.trainer.mtp_loader import load_mtp_sidecar

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt_dir = pathlib.Path(args.checkpoint)
    cfg_file = ckpt_dir / "config.json" if ckpt_dir.is_dir() else ckpt_dir.parent / "config.json"
    ckpt_cfg = json.loads(cfg_file.read_text(encoding="utf-8")) if cfg_file.is_file() else {}
    declared_mode = ckpt_cfg.get("mtp_finetune_mode")
    if declared_mode is None:
        sf_file = ckpt_dir if ckpt_dir.is_file() else ckpt_dir / "model.safetensors"
        if sf_file.is_file():
            with safe_open(str(sf_file), framework="pt", device="cpu") as sf:
                declared_mode = (sf.metadata() or {}).get("mtp_finetune_mode")
    if declared_mode is not None and str(declared_mode).lower() != "full":
        raise RuntimeError(
            f"Path 2 qat-mxfp4 requires mtp_finetune_mode='full' (got {declared_mode!r}); "
            "refusing to run Path 2 QAT on a Path 1 serving checkpoint."
        )
    draft = load_mtp_sidecar(
        args.checkpoint,
        DeepSeekV41DSparkConfig.from_pretrained(args.checkpoint),
        precision_dtype=torch.bfloat16,
    ).to(device)
    draft.num_anchors = int(args.anchors_per_seq)

    emb_w, head_w = load_target_embed_and_head_fast(args.target_model, torch.bfloat16)
    draft.initialize_embeddings_and_head(embed_tokens=emb_w.to(device), lm_head=head_w.to(device), freeze=True)
    del emb_w, head_w

    counts = inject_path2_mixed_mx_qat_lora(
        draft,
        expert_rank=args.expert_lora_rank,
        dense_rank=args.dense_lora_rank,
    )
    if counts["mxfp4_expert_linears"] + counts["mxfp8_dense_linears"] == 0:
        raise RuntimeError("Path 2 QAT wrapped zero linears (empty QAT); refusing to train.")
    trainable = [p for p in draft.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("Path 2 QAT has no trainable parameters (empty QAT); refusing to train.")
    print(
        f"[Path 2 MXFP4+MXFP8 QAT-LoRA] Wrapped {counts['mxfp4_expert_linears']} MXFP4 expert linears + "
        f"{counts['mxfp8_dense_linears']} MXFP8 dense linears; trainable params = {sum(p.numel() for p in trainable):,}"
    )

    ds = CacheDataset(cache_dir=args.target_cache)
    n_samples = min(len(ds), int(args.max_samples)) if args.max_samples > 0 else len(ds)
    indices = list(range(n_samples))
    rng = random.Random(args.seed)

    total_steps = max(1, math.ceil(n_samples * args.epochs / args.grad_accum))
    warmup_steps = max(1, int(total_steps * 0.05))
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warmup_steps
        if s < warmup_steps
        else 0.1 + 0.45 * (1.0 + math.cos(math.pi * min((s - warmup_steps) / max(1, total_steps - warmup_steps), 1.0))),
    )

    decay_gamma = 5.5 if int(draft.block_size) > 5 else 4.0
    draft.train()
    opt.zero_grad(set_to_none=True)
    step = 0
    updates = 0
    samples_done = 0
    for ep in range(args.epochs):
        rng.shuffle(indices)
        for i, s_idx in enumerate(indices):
            item = ds[s_idx]
            inp = item["input_ids"].unsqueeze(0).to(device=device, dtype=torch.long)
            lmask = item["loss_mask"].unsqueeze(0).to(device=device)
            th = item["target_hidden_states"].unsqueeze(0).to(device=device, dtype=torch.bfloat16)
            tl = item["target_last_hidden_states"].unsqueeze(0).to(device=device, dtype=torch.bfloat16)
            if inp.shape[1] < 24:
                raise RuntimeError(
                    f"Path 2 QAT sample {s_idx} is too short (seq_len={inp.shape[1]}); refusing to skip"
                )
            anchor_candidates = build_anchor_candidate_mask(
                seq_len=inp.shape[1], loss_mask=lmask
            )
            if not bool(anchor_candidates.any().item()):
                raise RuntimeError(
                    f"Path 2 QAT sample {s_idx} has no valid DSpark anchor supervision "
                    f"(requires two consecutive supervised tokens; seq_len={inp.shape[1]}, "
                    f"loss_tokens={int(lmask.sum().item())}); refusing to skip"
                )

            out = draft(input_ids=inp, target_hidden_states=th, loss_mask=lmask, target_last_hidden_states=tl)
            loss = compute_dspark_loss(
                outputs=out,
                loss_decay_gamma=decay_gamma,
                ce_loss_alpha=0.1,
                l1_loss_alpha=0.9,
                confidence_head_alpha=1.0,
            )
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite Path 2 QAT loss at epoch {ep + 1}, sample {s_idx}: {loss.detach().item()}"
                )
            (loss / args.grad_accum).backward()
            samples_done += 1

            if (i + 1) % args.grad_accum == 0 or (i + 1) == len(indices):
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                if not torch.isfinite(grad_norm):
                    raise RuntimeError(
                        f"Non-finite Path 2 QAT gradient norm at epoch {ep + 1}, sample {s_idx}"
                    )
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                updates += 1
                step += 1
                if step == 1 or step % 20 == 0:
                    print(f"  [Epoch {ep + 1}/{args.epochs} | Step {step}/{total_steps}] loss={loss.item():.4f}", flush=True)

    if updates == 0:
        raise RuntimeError("Path 2 QAT performed zero optimizer updates; refusing to emit a checkpoint.")
    expected_samples = n_samples * int(args.epochs)
    if samples_done != expected_samples:
        raise RuntimeError(
            f"Path 2 QAT processed {samples_done}/{expected_samples} samples; refusing partial run."
        )

    merged = merge_path2_mixed_mx_qat_lora(draft)
    assert merged == counts["mxfp4_expert_linears"] + counts["mxfp8_dense_linears"]

    out_p = pathlib.Path(args.output_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    clean_sd = {
        k: v.detach().to(device="cpu", dtype=(torch.float32 if _is_f32_mtp_key(k) else torch.bfloat16)).contiguous()
        for k, v in draft.state_dict().items()
        if not k.startswith(("embed_tokens.", "lm_head.", "rotary_emb."))
    }
    save_file(clean_sd, str(out_p / "model.safetensors"), metadata={"format": "pt", "producer": "deepspec_path2_qat_mxfp4"})
    cfg_dict = draft.config.to_dict()
    cfg_dict.update({"architectures": ["DeepSeekV41DSparkModel"], "has_embed_tokens": False, "torch_dtype": "bfloat16"})
    (out_p / "config.json").write_text(json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Saved merged Path-2 QAT-LoRA checkpoint ({len(clean_sd)} tensors) to {out_p}")


def cmd_export_full_shards(args: argparse.Namespace) -> None:
    export_path2_full_mxfp4_shards(
        trained_sidecar_dir=args.checkpoint,
        upstream_1214_dir=args.upstream_model,
        output_model_dir=args.output_dir,
        block_size=args.block_size,
        symlink_backbone_shards=not args.no_symlink_backbone,
        allow_unverified_local=args.allow_unverified_local,
    )


def cmd_self_test(_: argparse.Namespace) -> None:
    import tempfile
    from extract_bundled_dspark_1214 import map_deepspec_key_to_mtp

    torch.manual_seed(1214)
    mini_cfg = DeepSeekV41DSparkConfig(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=3,
        num_target_layers=40,
        target_layer_ids=[36, 37, 38],
        num_attention_heads=8,
        kv_latent_dim=64,
        qk_rope_head_dim=16,
        rope_in_place=True,
        q_lora_rank=32,
        o_lora_rank_per_group=32,
        o_num_groups=2,
        sliding_window=32,
        hc_mult=4,
        ffn_type="moe",
        moe_intermediate_size=32,
        num_routed_experts=4,
        num_experts_per_tok=2,
        num_shared_experts=1,
        block_size=8,
        mask_token_id=250,
        num_anchors=4,
        markov_rank=16,
        confidence_head_type="linear",
    )
    draft = DeepSeekV41DSparkModel(mini_cfg).to(torch.bfloat16)
    for n, p in draft.named_parameters():
        if ".hc_" in n or n.endswith("attn_sink"):
            p.data = p.data.float()

    # Empty QAT injection must be rejected (no matching linears)
    empty_rejected = False
    try:
        inject_path2_mixed_mx_qat_lora(nn.Sequential(nn.Linear(4, 4)))
    except RuntimeError as exc:
        empty_rejected = "empty QAT" in str(exc)
    assert empty_rejected, "empty QAT injection was not rejected"

    counts = inject_path2_mixed_mx_qat_lora(draft, expert_rank=4, dense_rank=8)
    assert counts["mxfp4_expert_linears"] == 3 * 4 * 3  # 36
    assert counts["mxfp8_dense_linears"] == 1 + 3 * (5 + 3)  # 25

    # `weight` property must return the SAME fake-quantized merged weight used by `forward`
    wo_a_mod = draft.layers[0].attn.wo_a
    assert isinstance(wo_a_mod, MixedMXQATLoRALinear)
    x_probe = torch.randn(2, wo_a_mod.in_features, dtype=torch.bfloat16)
    assert torch.equal(wo_a_mod(x_probe), F.linear(x_probe, wo_a_mod.weight, None))
    assert torch.equal(wo_a_mod.weight, mxfp8_32x32_ue8m0_ste(wo_a_mod.merged_weight()))

    inp = torch.randint(0, 240, (1, 32))
    lmask = torch.zeros((1, 32), dtype=torch.uint8)
    lmask[:, 6:30] = 1
    th = torch.randn(1, 32, 3 * 64, dtype=torch.bfloat16) * 0.02
    tl = torch.randn(1, 32, 64, dtype=torch.bfloat16) * 0.02

    out = draft(input_ids=inp, target_hidden_states=th, loss_mask=lmask, target_last_hidden_states=tl)
    assert out.confidence_pred is not None
    assert out.confidence_pred.shape == out.eval_mask.shape == (1, 4, 8)
    loss = compute_dspark_loss(outputs=out, loss_decay_gamma=5.5, ce_loss_alpha=0.1, l1_loss_alpha=0.9, confidence_head_alpha=1.0)
    assert torch.isfinite(loss), "non-finite DSpark QAT loss"
    loss.backward()

    wo_a_base_weights = 0
    wo_a_lora_a_grads = 0
    wo_a_lora_b_grads = []
    for name, p in draft.named_parameters():
        if ".attn.wo_a." not in name:
            continue
        if name.endswith(".attn.wo_a.base_weight"):
            # The frozen base weight must stay non-trainable and must never accumulate a grad.
            assert p.requires_grad is False, f"grouped wo_a base_weight must stay frozen on {name}"
            assert p.grad is None, f"frozen grouped wo_a base_weight received a gradient on {name}"
            wo_a_base_weights += 1
        elif name.endswith(".attn.wo_a.lora_a"):
            assert p.requires_grad is True, f"grouped wo_a lora_a must be trainable on {name}"
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"bad grouped wo_a lora_a grad on {name}"
            wo_a_lora_a_grads += 1
        elif name.endswith(".attn.wo_a.lora_b"):
            assert p.requires_grad is True, f"grouped wo_a lora_b must be trainable on {name}"
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"bad grouped wo_a lora_b grad on {name}"
            wo_a_lora_b_grads.append(p.grad)
        else:
            raise AssertionError(f"unexpected grouped wo_a parameter `{name}`")
    assert wo_a_base_weights == 3
    assert wo_a_lora_a_grads == 3
    assert len(wo_a_lora_b_grads) == 3
    for grad in wo_a_lora_b_grads:
        assert grad.abs().sum().item() > 0.0, "grouped wo_a lora_b grad is zero"

    assert merge_path2_mixed_mx_qat_lora(draft) == 36 + 25

    with tempfile.TemporaryDirectory() as tmp:
        up_dir = pathlib.Path(tmp) / "DeepSeek-V4.1-Flash-1214-mock"
        ft_dir = pathlib.Path(tmp) / "finetuned_path2"
        out_dir = pathlib.Path(tmp) / "repacked_path2_block8"
        up_dir.mkdir()
        ft_dir.mkdir()

        up_shard: dict[str, torch.Tensor] = {}
        ft_sd: dict[str, torch.Tensor] = {}
        for dst_k, v in draft.state_dict().items():
            if dst_k.startswith(("embed_tokens.", "lm_head.", "rotary_emb.")):
                continue
            ft_sd[dst_k] = v.clone() + 0.02
            mtp_k = map_deepspec_key_to_mtp(dst_k)
            if ".experts." in mtp_k and mtp_k.endswith(".weight"):
                qi8, scu8 = quantize_mxfp4_block32_ue8m0_i8(v.bfloat16())
                up_shard[mtp_k] = qi8
                up_shard[mtp_k[: -len(".weight")] + ".scale"] = scu8
            elif any(x in mtp_k for x in (".wq_a.", ".wq_b.", ".wkv.", ".wo_a.", ".wo_b.", ".main_proj.", ".shared_experts.")):
                qfp8, scu8 = quantize_fp8_block32_ue8m0(v.bfloat16())
                up_shard[mtp_k] = qfp8
                up_shard[mtp_k[: -len(".weight")] + ".scale"] = scu8
            else:
                up_shard[mtp_k] = v.clone()

        # Mock the real 48-shard layout: MTP keys live in shards 44-46; each of those shards also
        # carries non-MTP tensors (including a non-MTP scale-style key) that must be preserved.
        shard_names = [
            "model-00044-of-00048.safetensors",
            "model-00045-of-00048.safetensors",
            "model-00046-of-00048.safetensors",
        ]
        up_shards: dict[str, dict[str, torch.Tensor]] = {name: {} for name in shard_names}
        grouped_keys: dict[str, list[str]] = {}
        for mtp_k in sorted(up_shard):
            if mtp_k.endswith(".weight"):
                stem = mtp_k[: -len(".weight")]
            else:
                stem = mtp_k
                for suffix in SCALE_SUFFIXES:
                    if mtp_k.endswith(suffix):
                        stem = mtp_k[: -len(suffix)]
                        break
            grouped_keys.setdefault(stem, []).append(mtp_k)
        for idx, stem in enumerate(sorted(grouped_keys)):
            shard_name = shard_names[idx % len(shard_names)]
            for mtp_k in grouped_keys[stem]:
                up_shards[shard_name][mtp_k] = up_shard[mtp_k]
        for j, shard_name in enumerate(shard_names):
            plain_k = f"model.layers.{10 + j}.self_attn.q_proj.weight"
            plain_scale_k = f"model.layers.{10 + j}.self_attn.q_proj.weight_scale_inv"
            up_shards[shard_name][plain_k] = torch.randn(8, 8, dtype=torch.bfloat16)
            up_shards[shard_name][plain_scale_k] = torch.randint(120, 134, (8, 8), dtype=torch.uint8)
        wmap = {}
        for shard_name, sd in up_shards.items():
            save_file(sd, str(up_dir / shard_name))
            for k in sd:
                wmap[k] = shard_name
        (up_dir / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wmap}))
        (up_dir / "config.json").write_text(json.dumps({"text_config": {"dspark_block_size": 5}}))
        upstream_bytes = {name: (up_dir / name).read_bytes() for name in shard_names}

        save_file(ft_sd, str(ft_dir / "model.safetensors"))
        (ft_dir / "config.json").write_text(json.dumps(mini_cfg.to_dict()))

        # Refuse to write into the upstream 1214 directory
        refused = False
        try:
            export_path2_full_mxfp4_shards(
                trained_sidecar_dir=str(ft_dir),
                upstream_1214_dir=str(up_dir),
                output_model_dir=str(up_dir),
                block_size=8,
            )
        except RuntimeError as exc:
            refused = "upstream" in str(exc)
        assert refused, "writing into the upstream 1214 directory was not refused"
        assert {name: (up_dir / name).read_bytes() for name in shard_names} == upstream_bytes

        audit = export_path2_full_mxfp4_shards(
            trained_sidecar_dir=str(ft_dir),
            upstream_1214_dir=str(up_dir),
            output_model_dir=str(out_dir),
            block_size=8,
        )
        assert audit["mtp_shards_rewritten"] == sorted(shard_names)
        assert audit["routed_expert_mxfp4_i8_tensors_repacked"] == 36
        assert audit["dense_mxfp8_32x32_tensors_repacked"] == 25
        assert {name: (up_dir / name).read_bytes() for name in shard_names} == upstream_bytes

        for shard_name, sd in up_shards.items():
            with safe_open(str(out_dir / shard_name), framework="pt") as sf_out:
                out_keys = set(sf_out.keys())
                assert out_keys == set(sd.keys()), (shard_name, sorted(set(sd) - out_keys)[:4])
                for k, orig_v in sd.items():
                    if not k.startswith(("mtp.", "model.mtp.")):
                        assert torch.equal(sf_out.get_tensor(k), orig_v), f"Non-MTP tensor `{k}` mutated!"
                    elif k.endswith(".scale"):
                        assert sf_out.get_tensor(k).dtype in (torch.uint8, torch.int8)

        # Reject non-finite fine-tuned tensors
        bad_ft_dir = pathlib.Path(tmp) / "finetuned_path2_nonfinite"
        bad_out_dir = pathlib.Path(tmp) / "repacked_path2_nonfinite"
        bad_ft_dir.mkdir()
        bad_sd = dict(ft_sd)
        bad_sd["layers.0.attn.wo_a.weight"] = bad_sd["layers.0.attn.wo_a.weight"].clone()
        bad_sd["layers.0.attn.wo_a.weight"][0, 0] = float("nan")
        save_file(bad_sd, str(bad_ft_dir / "model.safetensors"))
        (bad_ft_dir / "config.json").write_text(json.dumps(mini_cfg.to_dict()))
        nonfinite_rejected = False
        try:
            export_path2_full_mxfp4_shards(
                trained_sidecar_dir=str(bad_ft_dir),
                upstream_1214_dir=str(up_dir),
                output_model_dir=str(bad_out_dir),
                block_size=8,
            )
        except ValueError as exc:
            nonfinite_rejected = "Non-finite" in str(exc)
        assert nonfinite_rejected, "non-finite fine-tuned tensor was not rejected"

    print("[PASS] Path 2 full MXFP4+MXFP8 QAT-LoRA STE & full shard 44-46 repacker (block_size=8) self-test passed!")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    p_qat = sub.add_parser("qat-mxfp4", help="Run 1-epoch mixed MXFP4 (experts) + MXFP8 (dense) QAT-LoRA")
    p_qat.add_argument("--checkpoint", required=True)
    p_qat.add_argument("--target-model", default="deepseek-ai/DeepSeek-V4.1-Flash-1214")
    p_qat.add_argument("--target-cache", required=True)
    p_qat.add_argument("--output-dir", required=True)
    p_qat.add_argument("--expert-lora-rank", type=int, default=8)
    p_qat.add_argument("--dense-lora-rank", type=int, default=16)
    p_qat.add_argument("--epochs", type=int, default=1)
    p_qat.add_argument("--lr", type=float, default=6e-5)
    p_qat.add_argument("--grad-accum", type=int, default=8)
    # Conservative QAT microbatch: 1 sample per forward, 32 anchor blocks per sequence
    p_qat.add_argument("--anchors-per-seq", type=int, default=32)
    p_qat.add_argument("--max-samples", type=int, default=20_000)
    p_qat.add_argument("--seed", type=int, default=42)
    p_qat.set_defaults(func=cmd_qat_mxfp4)

    p_ex = sub.add_parser("export-full-shards", help="Repack all 2401 MTP keys (including MXFP4 experts) into shards 44-46")
    p_ex.add_argument("--checkpoint", required=True)
    p_ex.add_argument("--upstream-model", default="deepseek-ai/DeepSeek-V4.1-Flash-1214")
    p_ex.add_argument("--output-dir", required=True)
    p_ex.add_argument("--block-size", type=int, default=None)
    p_ex.add_argument("--no-symlink-backbone", action="store_true")
    p_ex.add_argument("--allow-unverified-local", action="store_true")
    p_ex.set_defaults(func=cmd_export_full_shards)

    p_st = sub.add_parser("self-test")
    p_st.set_defaults(func=cmd_self_test)
    return p


if __name__ == "__main__":
    cli = build_parser().parse_args()
    cli.func(cli)
