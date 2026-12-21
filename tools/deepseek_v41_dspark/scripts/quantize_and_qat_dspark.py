#!/usr/bin/env python3
"""
BF16 -> FP8_DYNAMIC -> 1-Epoch NVFP4/MXFP4 QAT-LoRA -> NVFP4 & MXFP4 Exporter for `DeepSeekV41DSparkModel`.

Supports BOTH `DeepSeekV41DSparkModel` (`512`-row `mtp.0..2` ABI) architectures in `DeepSpec`:
1. Native 3-stage MoE-128 Top-3 + 512-row MLA-SWA-128 (`ffn_type="moe"` -> `1,176` whitelisted linears:
   `15` MLA projections [`wq_a`, `wq_b`, `wkv`, `wo_a`, `wo_b`] + `1,152` routed expert projections + `9` shared expert projections).
2. High-concurrency Dense-MLA (`ffn_type="dense"` -> `24` whitelisted linears:
   `15` MLA projections + `9` dense SwiGLU projections [`w1`, `w2`, `w3`]).

Strict BF16 / FP32 Exclusion Policy (Never Quantized):
- `main_proj.weight` (`15360 -> 5120` 3-layer mHC tap fusion)
- `layers.*.ffn.gate.weight` (BF16) & `bias` / `bias_vl` (FP32) (128-expert router logits & load-balance bias)
- `layers.*.hc_{attn,ffn}.{fn,base,scale}` & `layers.*.attn.attn_sink` (preserved strictly in FP32)
- `markov_head.*` (rank-256 semi-autoregressive head)
- `confidence_head.*` (`SingleLinearAcceptPredictor` / `AcceptRatePredictor` — prefix probability early-stopping calibration)
- All `DeepSeekRMSNorm` weights (`attn_norm`, `ffn_norm`, `q_norm`, `kv_norm`, `main_norm`, `norm`).

Includes explicit `uint8` packed tensor verification guarding against `Model-Optimizer#868`.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import re
import sys
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deepspec.modeling.dspark.deepseek_v41 import (  # noqa: E402
    DeepSeekV41DSparkConfig,
    DeepSeekV41DSparkModel,
)
from deepspec.modeling.dspark.loss import compute_dspark_loss  # noqa: E402


# Strict regex whitelist for 512-row MLA and FFN/Expert Linear modules (excludes router `ffn.gate`, `main_proj`, `markov_head`, `confidence_head`)
DSV41_WHITELIST_LINEAR_RE = re.compile(
    r"^layers\.\d+\.(?:"
    r"attn\.(?:wq_a|wq_b|wkv|wo_a|wo_b)|"
    r"ffn\.(?:w1|w2|w3)|"
    r"ffn\.shared_experts\.(?:w1|w2|w3)|"
    r"ffn\.experts\.\d+\.(?:w1|w2|w3)"
    r")$"
)

FP32_EXACT_KEY_RE = re.compile(
    r"^(?:layers\.\d+\.(?:hc_(?:attn|ffn)\.(?:fn|base|scale)|attn\.attn_sink|ffn\.gate\.bias(?:_vl)?))$"
)

E2M1_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
E2M1_MAX = 6.0
FP8_E4M3_MAX = 448.0
NVFP4_GROUP_SIZE = 16
MXFP4_BLOCK_SIZE = 32


def expected_whitelisted_linear_count(cfg: DeepSeekV41DSparkConfig) -> int:
    n_layers = int(cfg.num_hidden_layers)
    mla_per_layer = 5  # wq_a, wq_b, wkv, wo_a, wo_b
    if cfg.ffn_type == "moe":
        shared = 3 if int(cfg.num_shared_experts) > 0 else 0
        routed = 3 * int(cfg.num_routed_experts)
        return n_layers * (mla_per_layer + shared + routed)
    return n_layers * (mla_per_layer + 3)


def audit_model_whitelist(model: DeepSeekV41DSparkModel) -> dict[str, list[str]]:
    whitelisted: list[str] = []
    preserved_bf16: list[str] = []
    for name, mod in model.named_modules():
        if not name:
            continue
        if isinstance(mod, nn.Linear):
            if name in ("lm_head",):
                continue
            if DSV41_WHITELIST_LINEAR_RE.match(name):
                whitelisted.append(name)
            else:
                preserved_bf16.append(name)

    expected = expected_whitelisted_linear_count(model.config)
    if len(whitelisted) != expected:
        raise AssertionError(
            f"Whitelist count mismatch for ffn_type={model.config.ffn_type!r}: "
            f"got {len(whitelisted)}, expected {expected}"
        )
    for sensitive_prefix in ("main_proj", "fc", "markov_head", "confidence_head"):
        for w_name in whitelisted:
            if w_name.startswith(sensitive_prefix) or w_name.endswith(".ffn.gate"):
                raise AssertionError(f"Sensitive module `{w_name}` leaked into quantization whitelist!")
    return {
        "whitelisted_linears": sorted(whitelisted),
        "preserved_bf16_linears": sorted(preserved_bf16),
    }


def strip_serving_sidecar_state_dict(model: DeepSeekV41DSparkModel) -> dict[str, torch.Tensor]:
    clean: dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        name = k[len("_orig_mod.") :] if k.startswith("_orig_mod.") else k
        if name.startswith(("embed_tokens.", "lm_head.", "rotary_emb.")):
            continue
        t = v.detach().cpu()
        if FP32_EXACT_KEY_RE.match(name):
            clean[name] = t.to(torch.float32).contiguous()
        else:
            clean[name] = t.contiguous()
    return clean


def nvfp4_fake_quant_ste(x: torch.Tensor, group_size: int = NVFP4_GROUP_SIZE) -> torch.Tensor:
    """Blackwell NVFP4 (`group_size=16` E2M1 + `float8_e4m3fn` group scale + FP32 global scale) STE."""
    orig_dtype = x.dtype
    orig_shape = x.shape
    if orig_shape[-1] % group_size != 0:
        raise ValueError(f"NVFP4 requires last dim divisible by {group_size}, got {orig_shape}")

    xf = x.float()
    with torch.no_grad():
        amax_global = xf.abs().amax().clamp_min(1e-12)
        s_global = amax_global / (E2M1_MAX * FP8_E4M3_MAX)
        grouped = xf.reshape(-1, group_size)
        amax_group = grouped.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
        raw_group_scale = (amax_group / (E2M1_MAX * s_global)).clamp(max=FP8_E4M3_MAX)
        fp8_group_scale = (
            raw_group_scale.to(torch.float8_e4m3fn).float()
            if hasattr(torch, "float8_e4m3fn")
            else raw_group_scale
        )
        eff_scale = (s_global * fp8_group_scale).clamp_min(1e-12)
        scaled = (grouped / eff_scale).clamp(-E2M1_MAX, E2M1_MAX)
        signs = torch.sign(scaled)
        grid = torch.tensor(E2M1_LEVELS, device=x.device, dtype=torch.float32)
        idx = torch.argmin((scaled.abs().unsqueeze(-1) - grid).abs(), dim=-1)
        dq = (signs * grid[idx] * eff_scale).reshape(orig_shape).to(orig_dtype)
    return x + (dq - x).detach()


def mxfp4_fake_quant_ste(x: torch.Tensor, block_size: int = MXFP4_BLOCK_SIZE) -> torch.Tensor:
    """OCP / DeepSeek-V4.1 MXFP4 (`block_size=32` E2M1 + `UE8M0` power-of-two scale) STE."""
    orig_dtype = x.dtype
    orig_shape = x.shape
    if orig_shape[-1] % block_size != 0:
        raise ValueError(f"MXFP4 requires last dim divisible by {block_size}, got {orig_shape}")

    xf = x.float()
    with torch.no_grad():
        grouped = xf.reshape(-1, block_size)
        amax = grouped.abs().amax(dim=-1, keepdim=True).clamp_min(2.0**-126)
        exp = torch.ceil(torch.log2(amax / E2M1_MAX)).clamp(-127.0, 127.0)
        ue8m0_scale = torch.pow(2.0, exp)
        scaled = (grouped / ue8m0_scale).clamp(-E2M1_MAX, E2M1_MAX)
        signs = torch.sign(scaled)
        grid = torch.tensor(E2M1_LEVELS, device=x.device, dtype=torch.float32)
        idx = torch.argmin((scaled.abs().unsqueeze(-1) - grid).abs(), dim=-1)
        dq = (signs * grid[idx] * ue8m0_scale).reshape(orig_shape).to(orig_dtype)
    return x + (dq - x).detach()


class QATLoRALinear(nn.Module):
    def __init__(
        self,
        base: nn.Linear,
        *,
        rank: int = 16,
        alpha: float = 32.0,
        fmt: str = "nvfp4",
        mode: str = "w4a16",
    ) -> None:
        super().__init__()
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.scaling = float(alpha) / float(rank)
        self.fmt = fmt
        self.mode = mode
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

    def _quant_ste(self, t: torch.Tensor) -> torch.Tensor:
        return mxfp4_fake_quant_ste(t) if self.fmt == "mxfp4" else nvfp4_fake_quant_ste(t)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_fq = self._quant_ste(self.merged_weight())
        x_in = self._quant_ste(x) if self.mode == "w4a4" else x
        return F.linear(x_in, w_fq, None)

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


def inject_qat_lora(
    model: DeepSeekV41DSparkModel,
    *,
    rank: int = 16,
    alpha: float = 32.0,
    fmt: str = "nvfp4",
    mode: str = "w4a16",
    keep_heads_trainable: bool = True,
) -> list[str]:
    audit_model_whitelist(model)
    for name, p in model.named_parameters():
        if keep_heads_trainable and name.startswith(("markov_head.", "confidence_head.")):
            p.requires_grad_(True)
        else:
            p.requires_grad_(False)

    wrapped: list[str] = []
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and DSV41_WHITELIST_LINEAR_RE.match(name):
            parent_path, attr = name.rsplit(".", 1)
            setattr(
                model.get_submodule(parent_path),
                attr,
                QATLoRALinear(mod, rank=rank, alpha=alpha, fmt=fmt, mode=mode),
            )
            wrapped.append(name)

    expected = expected_whitelisted_linear_count(model.config)
    assert len(wrapped) == expected, f"Expected {expected} wrapped QAT-LoRA linears, got {len(wrapped)}"
    return sorted(wrapped)


def merge_qat_lora(model: DeepSeekV41DSparkModel) -> int:
    count = 0
    for name, mod in list(model.named_modules()):
        if isinstance(mod, QATLoRALinear):
            parent_path, attr = name.rsplit(".", 1)
            setattr(model.get_submodule(parent_path), attr, mod.to_merged_linear())
            count += 1
    return count


def quantize_weight_fp8_per_channel(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[out, in]` BF16 weight to `float8_e4m3fn` + `[out, 1]` FP32 per-channel `weight_scale`."""
    wf = w.float()
    amax = wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    scale = (amax / FP8_E4M3_MAX).to(torch.float32)
    q = (wf / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return q.contiguous(), scale.contiguous()


def pack_e2m1_nibbles_uint8(signed_vals: torch.Tensor) -> torch.Tensor:
    """Pack `[..., K]` quantized E2M1 grid values (`{-6..-0.5, 0, +0.5..+6}`) into `[..., K//2]` `uint8`."""
    grid = torch.tensor(E2M1_LEVELS, device=signed_vals.device, dtype=torch.float32)
    mag_idx = torch.argmin((signed_vals.abs().unsqueeze(-1) - grid).abs(), dim=-1).to(torch.uint8)
    sign_bit = torch.where(
        signed_vals < 0,
        torch.tensor(8, device=signed_vals.device, dtype=torch.uint8),
        torch.tensor(0, device=signed_vals.device, dtype=torch.uint8),
    )
    nibbles = (sign_bit | mag_idx).reshape(*signed_vals.shape[:-1], signed_vals.shape[-1] // 2, 2)
    packed = (nibbles[..., 0] & 0x0F) | ((nibbles[..., 1] & 0x0F) << 4)
    return packed.to(torch.uint8).contiguous()


def quantize_weight_nvfp4_packed(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Pack `[out, in]` BF16 weight into Blackwell NVFP4 (`ModelOpt` / `compressed-tensors` compatible):
    - `weight`: `uint8` `[out, in // 2]` (explicitly verified `uint8`, avoiding `Model-Optimizer#868`)
    - `weight_scale`: `float8_e4m3fn` `[out, in // 16]`
    - `weight_scale_2`: `float32` scalar `[1]`
    """
    out_f, in_f = w.shape
    if in_f % NVFP4_GROUP_SIZE != 0:
        raise ValueError(f"NVFP4 requires in_features divisible by 16, got {w.shape}")
    wf = w.float()
    amax_global = wf.abs().amax().clamp_min(1e-12)
    s_global = (amax_global / (E2M1_MAX * FP8_E4M3_MAX)).reshape(1).to(torch.float32)

    grouped = wf.reshape(out_f, in_f // NVFP4_GROUP_SIZE, NVFP4_GROUP_SIZE)
    amax_group = grouped.abs().amax(dim=-1).clamp_min(1e-12)
    fp8_group_scale = (amax_group / (E2M1_MAX * s_global)).clamp(max=FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    eff_scale = (s_global * fp8_group_scale.float()).clamp_min(1e-12).unsqueeze(-1)
    scaled = (grouped / eff_scale).clamp(-E2M1_MAX, E2M1_MAX).reshape(out_f, in_f)

    packed_u8 = pack_e2m1_nibbles_uint8(scaled)
    assert packed_u8.dtype == torch.uint8 and packed_u8.shape == (out_f, in_f // 2)
    return packed_u8, fp8_group_scale.contiguous(), s_global.contiguous()


def quantize_weight_mxfp4_packed(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Pack `[out, in]` BF16 weight into OCP / DeepSeek-V4.1 MXFP4 (`block_size=32` + `UE8M0` scale):
    - `weight`: `uint8` `[out, in // 2]`
    - `weight_scale_inv`: `uint8` `[out, in // 32]` (`UE8M0` biased exponent `e + 127`)
    """
    out_f, in_f = w.shape
    if in_f % MXFP4_BLOCK_SIZE != 0:
        raise ValueError(f"MXFP4 requires in_features divisible by 32, got {w.shape}")
    wf = w.float().reshape(out_f, in_f // MXFP4_BLOCK_SIZE, MXFP4_BLOCK_SIZE)
    amax = wf.abs().amax(dim=-1).clamp_min(2.0**-126)
    exp = torch.ceil(torch.log2(amax / E2M1_MAX)).clamp(-127.0, 127.0)
    ue8m0_u8 = (exp.to(torch.int32) + 127).clamp(0, 254).to(torch.uint8)
    scale = torch.ldexp(torch.ones_like(amax, dtype=torch.float32), ue8m0_u8.to(torch.int32) - 127).unsqueeze(-1)
    scaled = (wf / scale).clamp(-E2M1_MAX, E2M1_MAX).reshape(out_f, in_f)
    packed_u8 = pack_e2m1_nibbles_uint8(scaled)
    assert packed_u8.dtype == torch.uint8 and packed_u8.shape == (out_f, in_f // 2)
    return packed_u8, ue8m0_u8.contiguous()


def export_quantized_dspark(
    *,
    model: DeepSeekV41DSparkModel,
    output_dir: str,
    fmt: str,
) -> dict[str, Any]:
    audit = audit_model_whitelist(model)
    whitelist_set = set(audit["whitelisted_linears"])
    base_sd = strip_serving_sidecar_state_dict(model)

    quant_sd: dict[str, torch.Tensor] = {}
    quant_count = 0
    for key, val in base_sd.items():
        mod_name = key[: -len(".weight")] if key.endswith(".weight") else ""
        if mod_name in whitelist_set:
            if fmt == "fp8":
                qw, sc = quantize_weight_fp8_per_channel(val)
                quant_sd[key] = qw
                quant_sd[f"{mod_name}.weight_scale"] = sc
            elif fmt == "nvfp4":
                qw, g_sc, glob_sc = quantize_weight_nvfp4_packed(val)
                quant_sd[key] = qw
                quant_sd[f"{mod_name}.weight_scale"] = g_sc
                quant_sd[f"{mod_name}.weight_scale_2"] = glob_sc
            elif fmt == "mxfp4":
                qw, ue8m0 = quantize_weight_mxfp4_packed(val)
                quant_sd[key] = qw
                quant_sd[f"{key}_scale_inv"] = ue8m0
            else:
                raise ValueError(f"Unsupported quantization format: {fmt!r}")
            quant_count += 1
        elif FP32_EXACT_KEY_RE.match(key):
            quant_sd[key] = val.to(torch.float32).contiguous()
        else:
            quant_sd[key] = val.to(torch.bfloat16).contiguous() if val.is_floating_point() else val

    assert quant_count == len(whitelist_set)
    if fmt in ("nvfp4", "mxfp4"):
        # Model-Optimizer#868 explicit guard: every quantized weight MUST stay packed `uint8`
        for mod_name in whitelist_set:
            w_t = quant_sd[f"{mod_name}.weight"]
            if w_t.dtype != torch.uint8:
                raise RuntimeError(
                    f"Model-Optimizer#868 unpacking regression detected on `{mod_name}.weight`: got {w_t.dtype}"
                )

    out_p = pathlib.Path(output_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    save_file(
        quant_sd,
        str(out_p / "model.safetensors"),
        metadata={
            "format": "pt",
            "producer": f"deepspec_dspark_{fmt}",
            "target_revision_lock": "deepseek-v4.1-flash-1214",
        },
    )

    ignore_list = [
        "lm_head",
        "embed_tokens",
        "main_proj",
        "re:.*ffn\\.gate$",
        "re:.*hc_(?:attn|ffn)\\..*",
        "re:.*attn\\.attn_sink$",
        "re:^markov_head\\..*",
        "re:^confidence_head\\..*",
    ]
    cfg_dict = model.config.to_dict()
    cfg_dict.update(
        {
            "architectures": ["DeepSeekV41DSparkModel"],
            "model_type": "deepseek_v41_dspark",
            "has_embed_tokens": False,
            "tie_word_embeddings": False,
            "torch_dtype": "bfloat16",
            "target_revision_lock": "deepseek-v4.1-flash-1214",
            "quantization_config": {
                "quant_method": "compressed-tensors" if fmt != "mxfp4" else "mxfp4",
                "format": "float-quantized"
                if fmt == "fp8"
                else ("nvfp4-pack-quantized" if fmt == "nvfp4" else "mxfp4_e2m1_ue8m0"),
                "group_size": None if fmt == "fp8" else (16 if fmt == "nvfp4" else 32),
                "ignore": ignore_list,
                "whitelisted_linear_count": quant_count,
            },
        }
    )
    cfg_dict.pop("_attn_implementation", None)
    (out_p / "config.json").write_text(json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8")

    total_bytes = sum(t.numel() * t.element_size() for t in quant_sd.values())
    summary = {
        "format": fmt,
        "ffn_type": model.config.ffn_type,
        "whitelisted_linears_quantized": quant_count,
        "preserved_bf16_linears": audit["preserved_bf16_linears"],
        "total_tensors": len(quant_sd),
        "total_mib": round(total_bytes / (1024**2), 2),
        "output_dir": str(out_p),
    }
    (out_p / "quantization_audit.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def cmd_audit_whitelist(args: argparse.Namespace) -> None:
    cfg = DeepSeekV41DSparkConfig(ffn_type=args.ffn_type)
    with torch.device("meta"):
        model = DeepSeekV41DSparkModel(cfg)
    audit = audit_model_whitelist(model)
    print(
        json.dumps(
            {
                "ffn_type": args.ffn_type,
                "whitelisted_linear_count": len(audit["whitelisted_linears"]),
                "preserved_bf16_linears": audit["preserved_bf16_linears"],
                "sample_whitelisted": audit["whitelisted_linears"][:8],
            },
            indent=2,
        )
    )


def cmd_export_quant(args: argparse.Namespace, fmt: str) -> None:
    model = DeepSeekV41DSparkModel.from_pretrained(
        args.checkpoint,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    export_quantized_dspark(model=model, output_dir=args.output_dir, fmt=fmt)


def cmd_qat_lora(args: argparse.Namespace) -> None:
    from deepspec.data import CacheDataset
    from deepspec.trainer.dflash2_trainer import load_target_embed_and_head_fast

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    draft = DeepSeekV41DSparkModel.from_pretrained(
        args.checkpoint,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device)
    draft.num_anchors = int(args.anchors_per_seq)

    emb_w, head_w = load_target_embed_and_head_fast(args.target_model, torch.bfloat16)
    draft.initialize_embeddings_and_head(
        embed_tokens=emb_w.to(device),
        lm_head=head_w.to(device),
        freeze=True,
    )
    del emb_w, head_w

    wrapped = inject_qat_lora(
        draft,
        rank=args.lora_rank,
        alpha=args.lora_alpha,
        fmt=args.quant_format,
        mode=args.mode,
    )
    trainable = [p for p in draft.parameters() if p.requires_grad]
    print(
        f"[DSpark QAT-LoRA] Wrapped {len(wrapped)} linears ({args.quant_format}/{args.mode}); "
        f"trainable params = {sum(p.numel() for p in trainable):,}"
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

    loss_gamma = 5.5 if int(draft.config.block_size) >= 8 else 4.0
    draft.train()
    opt.zero_grad(set_to_none=True)
    step = 0
    for ep in range(args.epochs):
        rng.shuffle(indices)
        for i, sample_idx in enumerate(indices):
            item = ds[sample_idx]
            inp = item["input_ids"].unsqueeze(0).to(device=device, dtype=torch.long)
            lmask = item["loss_mask"].unsqueeze(0).to(device=device)
            th = item["target_hidden_states"].unsqueeze(0).to(device=device, dtype=torch.bfloat16)
            tl = item["target_last_hidden_states"].unsqueeze(0).to(device=device, dtype=torch.bfloat16)
            if inp.shape[1] < 24 or int(lmask.sum().item()) < 8:
                continue

            out = draft(
                input_ids=inp,
                target_hidden_states=th,
                loss_mask=lmask,
                target_last_hidden_states=tl,
            )
            loss = compute_dspark_loss(
                outputs=out,
                loss_decay_gamma=loss_gamma,
                ce_loss_alpha=0.1,
                l1_loss_alpha=0.9,
                confidence_head_alpha=1.0,
            )
            (loss / args.grad_accum).backward()

            if (i + 1) % args.grad_accum == 0 or (i + 1) == len(indices):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step == 1 or step % 20 == 0:
                    print(f"  [Epoch {ep + 1}/{args.epochs} | Step {step}/{total_steps}] loss={loss.item():.4f}", flush=True)

    merged_count = merge_qat_lora(draft)
    assert merged_count == len(wrapped)

    out_p = pathlib.Path(args.output_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    clean_sd = strip_serving_sidecar_state_dict(draft)
    save_file(
        clean_sd,
        str(out_p / "model.safetensors"),
        metadata={"format": "pt", "producer": "deepspec_dspark_qat_lora", "target_revision_lock": "deepseek-v4.1-flash-1214"},
    )
    cfg_dict = draft.config.to_dict()
    cfg_dict.update(
        {
            "architectures": ["DeepSeekV41DSparkModel"],
            "model_type": "deepseek_v41_dspark",
            "has_embed_tokens": False,
            "tie_word_embeddings": False,
            "torch_dtype": "bfloat16",
            "target_revision_lock": "deepseek-v4.1-flash-1214",
        }
    )
    cfg_dict.pop("_attn_implementation", None)
    (out_p / "config.json").write_text(json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Saved merged BF16 QAT-LoRA DSpark sidecar ({len(clean_sd)} tensors) to {out_p}")


def cmd_self_test(_: argparse.Namespace) -> None:
    import tempfile

    torch.manual_seed(42)
    # 1. Verify exact 1,176-linear whitelist on full MoE config and 24-linear whitelist on Dense config
    with torch.device("meta"):
        full_moe = DeepSeekV41DSparkModel(DeepSeekV41DSparkConfig(ffn_type="moe"))
        full_dense = DeepSeekV41DSparkModel(DeepSeekV41DSparkConfig(ffn_type="dense"))
    moe_audit = audit_model_whitelist(full_moe)
    dense_audit = audit_model_whitelist(full_dense)
    assert len(moe_audit["whitelisted_linears"]) == 1176
    assert len(dense_audit["whitelisted_linears"]) == 24

    # 2. Run live forward + backward QAT-LoRA STE + FP8 / NVFP4 / MXFP4 export on compact MoE model (block_size=8)
    mini_cfg = DeepSeekV41DSparkConfig(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=3,
        num_target_layers=40,
        target_layer_ids=[36, 37, 38],
        num_attention_heads=8,
        kv_latent_dim=32,
        qk_rope_head_dim=16,
        q_lora_rank=32,
        o_lora_rank_per_group=32,
        o_num_groups=4,
        sliding_window=32,
        ffn_type="moe",
        moe_intermediate_size=32,
        num_routed_experts=4,
        num_experts_per_tok=2,
        num_shared_experts=1,
        block_size=8,
        mask_token_id=250,
        num_anchors=4,
        markov_rank=32,
        markov_head_type="rnn",
    )
    mini_cfg._attn_implementation = "sdpa"
    draft = DeepSeekV41DSparkModel(mini_cfg).to(torch.bfloat16)

    wrapped = inject_qat_lora(draft, rank=4, alpha=8.0, fmt="nvfp4", mode="w4a16")
    assert len(wrapped) == expected_whitelisted_linear_count(mini_cfg)  # 3 * (5 + 3 + 12) = 60

    inp = torch.randint(0, 240, (1, 32))
    lmask = torch.zeros((1, 32), dtype=torch.uint8)
    lmask[:, 6:30] = 1
    th = torch.randn(1, 32, 3 * 64, dtype=torch.bfloat16) * 0.02
    tl = torch.randn(1, 32, 64, dtype=torch.bfloat16) * 0.02

    fwd = draft(input_ids=inp, target_hidden_states=th, loss_mask=lmask, target_last_hidden_states=tl)
    loss = compute_dspark_loss(
        outputs=fwd,
        loss_decay_gamma=5.5,
        ce_loss_alpha=0.1,
        l1_loss_alpha=0.9,
        confidence_head_alpha=1.0,
    )
    loss.backward()
    grad_norm = sum(
        p.grad.float().norm().item() for p in draft.parameters() if p.requires_grad and p.grad is not None
    )
    assert grad_norm > 0.0
    assert merge_qat_lora(draft) == len(wrapped)

    with tempfile.TemporaryDirectory() as tmp:
        for fmt in ("fp8", "nvfp4", "mxfp4"):
            summary = export_quantized_dspark(
                model=draft,
                output_dir=str(pathlib.Path(tmp) / fmt),
                fmt=fmt,
            )
            assert summary["whitelisted_linears_quantized"] == len(wrapped)

    print(
        "[PASS] quantize_and_qat_dspark 1176/24 whitelist audit, block8 NVFP4 QAT-LoRA STE, "
        "and FP8 / NVFP4 / MXFP4 uint8 export self-test passed!"
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    p_au = sub.add_parser("audit-whitelist")
    p_au.add_argument("--ffn-type", choices=["moe", "dense"], default="moe")
    p_au.set_defaults(func=cmd_audit_whitelist)

    for fmt in ("fp8", "nvfp4", "mxfp4"):
        p_q = sub.add_parser(fmt, help=f"Export {fmt.upper()} quantized DSpark sidecar")
        p_q.add_argument("--checkpoint", required=True)
        p_q.add_argument("--output-dir", required=True)
        p_q.set_defaults(func=lambda a, _f=fmt: cmd_export_quant(a, _f))

    p_qat = sub.add_parser("qat-lora", help="Run 1-epoch on-policy NVFP4/MXFP4 QAT-LoRA recovery")
    p_qat.add_argument("--checkpoint", required=True)
    p_qat.add_argument("--target-model", default="deepseek-ai/DeepSeek-V4.1-Flash-1214")
    p_qat.add_argument("--target-cache", required=True)
    p_qat.add_argument("--output-dir", required=True)
    p_qat.add_argument("--quant-format", choices=["nvfp4", "mxfp4"], default="nvfp4")
    p_qat.add_argument("--mode", choices=["w4a16", "w4a4"], default="w4a16")
    p_qat.add_argument("--lora-rank", type=int, default=16)
    p_qat.add_argument("--lora-alpha", type=float, default=32.0)
    p_qat.add_argument("--epochs", type=int, default=1)
    p_qat.add_argument("--lr", type=float, default=8e-5)
    p_qat.add_argument("--grad-accum", type=int, default=8)
    p_qat.add_argument("--anchors-per-seq", type=int, default=128)
    p_qat.add_argument("--max-samples", type=int, default=20_000)
    p_qat.add_argument("--seed", type=int, default=42)
    p_qat.set_defaults(func=cmd_qat_lora)

    p_st = sub.add_parser("self-test")
    p_st.set_defaults(func=cmd_self_test)
    return p


if __name__ == "__main__":
    cli = build_parser().parse_args()
    cli.func(cli)
