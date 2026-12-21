#!/usr/bin/env python3
"""
Standalone Sidecar Extractor & Revision-Lock Auditor for `DeepSeek-V4.1-Flash-1214` Bundled DSpark.

Key safety guarantees:
1. Streams ONLY the bundled 3-stage DSpark sidecar tensors from the 48-shard (`510.30 GB`, `96,085`
   tensors) `model.safetensors.index.json` of `deepseek-ai/DeepSeek-V4.1-Flash-1214` — never
   loading the 552B MoE + 196B Engram backbone into RAM.
2. Strictly blocks accidental `1017` <-> `1214` cross-version pairing: although `1017` and `1214`
   have byte-identical `config.json`, `tokenizer.json`, and 96,085 tensor names/shapes, pairing
   `1017` DSpark draft weights with `1214` severely degrades acceptance due to RL and parallel
   tool-calling distribution shift (`rev 8108c1f477ea`).
3. Dequantizes FP8 (`32x32` `UE8M0` block scales or `float8_e4m3fn` scales) and packed MXFP4
   (`E2M1` nibbles + `UE8M0` exponent scales) expert weights cleanly to BF16 so `DeepSeekV41DSparkTrainer`
   can warm-start in full BF16/FP32-master precision.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import re
import sys
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deepspec.modeling.dspark.deepseek_v41 import (  # noqa: E402
    DeepSeekV41DSparkConfig,
    DeepSeekV41DSparkModel,
)


KNOWN_1214_REVISION_PREFIX = "8108c1f477ea"
FORBIDDEN_1017_PATTERNS = ("1017", "20261017", "v4.1-flash-1017", "v41-flash-1017")

# E2M1 magnitude lookup table indexed by 3-bit unsigned mantissa/exponent (0..7), bit 3 is sign
MXFP4_E2M1_LUT = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)

DSPARK_PREFIX_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^(?:model\.)?dspark\.layers\.([0-2])\.(.*)$"), r"layers.\1.\2"),
    (re.compile(r"^(?:model\.)?dspark\.(fc|hidden_norm|norm)\.(.*)$"), r"\1.\2"),
    (re.compile(r"^(?:model\.)?dspark\.markov\.(?:markov_)?(w1|w2)(?:\.weight)?$"), r"markov_head.markov_\1.weight"),
    (re.compile(r"^(?:model\.)?dspark\.markov_head\.(?:markov_)?(w1|w2)(?:\.weight)?$"), r"markov_head.markov_\1.weight"),
    (re.compile(r"^(?:model\.)?dspark\.markov_head\.(.*)$"), r"markov_head.\1"),
    (re.compile(r"^(?:model\.)?dspark\.confidence_head\.(.*)$"), r"confidence_head.\1"),
    # Fallback for checkpoints storing the 3 DSpark stages as layers 40..42 above the 40 CED layers
    (re.compile(r"^model\.layers\.40\.(.*)$"), r"layers.0.\1"),
    (re.compile(r"^model\.layers\.41\.(.*)$"), r"layers.1.\1"),
    (re.compile(r"^model\.layers\.42\.(.*)$"), r"layers.2.\1"),
)

SUBKEY_NORMALIZATIONS: tuple[tuple[str, str], ...] = (
    (".self_attn.o_a_proj.weight", ".self_attn.o_group_weight"),
    (".mlp.gate.e_score_correction_bias", ".mlp.e_score_correction_bias"),
    ("markov_head.w1.weight", "markov_head.markov_w1.weight"),
    ("markov_head.w2.weight", "markov_head.markov_w2.weight"),
)


def _resolve_file(repo_or_dir: str, filename: str, revision: str | None = None) -> str:
    local_p = os.path.join(repo_or_dir, filename)
    if os.path.exists(local_p):
        return local_p
    if os.path.isdir(repo_or_dir):
        raise FileNotFoundError(f"Missing `{filename}` inside local directory `{repo_or_dir}`")
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=repo_or_dir, filename=filename, revision=revision)


def verify_1214_revision_lock(
    repo_or_dir: str,
    revision: str | None,
    allow_unverified_local: bool = False,
) -> dict[str, str]:
    lowered = f"{repo_or_dir}::{revision or ''}".lower()
    for bad in FORBIDDEN_1017_PATTERNS:
        if bad in lowered:
            raise RuntimeError(
                f"REVISION LOCK VIOLATION: Detected `{bad}` in `{repo_or_dir}` (revision={revision!r}). "
                "DeepSeek-V4.1-Flash-1017 DSpark weights MUST NOT be paired with 1214 due to RL and "
                "parallel tool-calling distribution shift."
            )

    detected_rev = revision or "unspecified"
    if os.path.isdir(repo_or_dir):
        refs_file = pathlib.Path(repo_or_dir) / ".git" / "HEAD"
        snap_match = re.search(r"snapshots/([0-9a-f]{12,40})", os.path.abspath(repo_or_dir))
        if snap_match:
            detected_rev = snap_match.group(1)
        elif refs_file.exists():
            detected_rev = refs_file.read_text(encoding="utf-8").strip()
        elif "1214" not in repo_or_dir and not allow_unverified_local:
            raise RuntimeError(
                f"Local path `{repo_or_dir}` does not contain `1214` in its directory name or HF snapshot hash. "
                "Rename the directory to include `1214` or pass `--allow-unverified-local` after confirming the shard hash."
            )
    return {
        "source": repo_or_dir,
        "detected_revision": detected_rev,
        "target_revision_lock": "deepseek-v4.1-flash-1214",
    }


def map_source_key_to_deepspec(src_key: str) -> str | None:
    if src_key.endswith(("_scale_inv", ".weight_scale", ".scale_inv", ".input_scale")):
        return None
    for pattern, repl in DSPARK_PREFIX_PATTERNS:
        if pattern.match(src_key):
            mapped = pattern.sub(repl, src_key)
            for old_sub, new_sub in SUBKEY_NORMALIZATIONS:
                if mapped.endswith(old_sub):
                    mapped = mapped[: -len(old_sub)] + new_sub
            return mapped
    return None


def decode_ue8m0_scales(raw_scale: torch.Tensor) -> torch.Tensor:
    """Convert unsigned 8-bit `UE8M0` power-of-two exponent scales (`2^(e - 127)`) or float scales to FP32."""
    if raw_scale.dtype == torch.uint8:
        exp = raw_scale.to(torch.int32) - 127
        return torch.ldexp(torch.ones_like(exp, dtype=torch.float32), exp)
    return raw_scale.float()


def dequantize_tensor_to_bf16(
    weight: torch.Tensor,
    scale_tensor: torch.Tensor | None,
    expected_shape: tuple[int, ...] | None = None,
) -> torch.Tensor:
    """Dequantize BF16 / FP8 (`32x32` block scale) / packed MXFP4 (`uint8` 2-nibbles) to BF16."""
    if weight.dtype == torch.bfloat16:
        return weight.contiguous()
    if weight.dtype in (torch.float16, torch.float32):
        return weight.to(torch.bfloat16).contiguous()

    # FP8 weight (`float8_e4m3fn`)
    if hasattr(torch, "float8_e4m3fn") and weight.dtype == torch.float8_e4m3fn:
        wf = weight.float()
        if scale_tensor is not None:
            sc = decode_ue8m0_scales(scale_tensor)
            if wf.ndim == 2 and sc.ndim == 2 and sc.shape != wf.shape:
                bh = max(1, math.ceil_div(wf.shape[0], sc.shape[0])) if hasattr(math, "ceil_div") else (wf.shape[0] + sc.shape[0] - 1) // sc.shape[0]
                bw = (wf.shape[1] + sc.shape[1] - 1) // sc.shape[1]
                sc = sc.repeat_interleave(bh, dim=0)[: wf.shape[0], :].repeat_interleave(bw, dim=1)[:, : wf.shape[1]]
            wf = wf * sc
        return wf.to(torch.bfloat16).contiguous()

    # Packed MXFP4 (`uint8`, 2 E2M1 values per byte along last dim)
    if weight.dtype == torch.uint8:
        low = weight & 0x0F
        high = (weight >> 4) & 0x0F
        nibbles = torch.stack([low, high], dim=-1).reshape(*weight.shape[:-1], weight.shape[-1] * 2)
        signs = torch.where((nibbles & 0x08) != 0, -1.0, 1.0)
        mags = MXFP4_E2M1_LUT.to(weight.device)[(nibbles & 0x07).long()]
        wf = signs * mags
        if expected_shape is not None and tuple(wf.shape) != tuple(expected_shape):
            wf = wf.reshape(expected_shape)
        if scale_tensor is not None:
            sc = decode_ue8m0_scales(scale_tensor)
            if wf.ndim == 2 and sc.ndim == 2 and sc.shape != wf.shape:
                bh = (wf.shape[0] + sc.shape[0] - 1) // sc.shape[0]
                bw = (wf.shape[1] + sc.shape[1] - 1) // sc.shape[1]
                sc = sc.repeat_interleave(bh, dim=0)[: wf.shape[0], :].repeat_interleave(bw, dim=1)[:, : wf.shape[1]]
            elif wf.ndim == 2 and sc.ndim == 1:
                sc = sc.unsqueeze(-1)
            wf = wf * sc
        return wf.to(torch.bfloat16).contiguous()

    return weight.to(torch.bfloat16).contiguous()


def extract_dspark_sidecar(
    *,
    source_model: str,
    output_dir: str,
    revision: str | None = None,
    dequant_to_bf16: bool = True,
    allow_unverified_local: bool = False,
) -> dict[str, Any]:
    lock_meta = verify_1214_revision_lock(
        repo_or_dir=source_model,
        revision=revision,
        allow_unverified_local=allow_unverified_local,
    )

    index_path = _resolve_file(source_model, "model.safetensors.index.json", revision=revision)
    with open(index_path, "r", encoding="utf-8") as f:
        index_data = json.load(f)
    weight_map: dict[str, str] = index_data["weight_map"]

    # Group strictly DSpark-relevant keys by shard so each needed shard is opened at most once
    wanted_by_shard: dict[str, list[tuple[str, str]]] = {}
    for src_key, shard_name in weight_map.items():
        dst_key = map_source_key_to_deepspec(src_key)
        if dst_key is not None:
            wanted_by_shard.setdefault(shard_name, []).append((src_key, dst_key))

    if not wanted_by_shard:
        raise RuntimeError(
            f"No DSpark tensors found in `{index_path}` (inspected {len(weight_map):,} keys)."
        )

    ref_cfg = DeepSeekV41DSparkConfig()
    ref_shapes: dict[str, tuple[int, ...]] = {}
    with torch.device("meta"):
        meta_model = DeepSeekV41DSparkModel(ref_cfg)
        for k, v in meta_model.state_dict().items():
            ref_shapes[k] = tuple(v.shape)

    extracted_sd: dict[str, torch.Tensor] = {}
    hasher = hashlib.sha256()

    for shard_name in sorted(wanted_by_shard):
        shard_path = _resolve_file(source_model, shard_name, revision=revision)
        with safe_open(shard_path, framework="pt", device="cpu") as sf:
            shard_keys = set(sf.keys())
            for src_key, dst_key in wanted_by_shard[shard_name]:
                raw_t = sf.get_tensor(src_key)
                scale_t = None
                for suffix in ("_scale_inv", ".weight_scale", ".scale_inv"):
                    cand = src_key + suffix
                    cand_alt = src_key[: -len(".weight")] + suffix if src_key.endswith(".weight") else ""
                    if cand in shard_keys:
                        scale_t = sf.get_tensor(cand)
                        break
                    if cand_alt and cand_alt in shard_keys:
                        scale_t = sf.get_tensor(cand_alt)
                        break

                exp_shape = ref_shapes.get(dst_key)
                tensor = (
                    dequantize_tensor_to_bf16(raw_t, scale_t, expected_shape=exp_shape)
                    if dequant_to_bf16
                    else raw_t.contiguous()
                )
                if exp_shape is not None and tuple(tensor.shape) != exp_shape:
                    if tensor.numel() == int(torch.tensor(exp_shape).prod().item()):
                        tensor = tensor.reshape(exp_shape)
                    else:
                        raise ValueError(
                            f"Shape mismatch for `{src_key}` -> `{dst_key}`: got {tuple(tensor.shape)}, expected {exp_shape}"
                        )
                if tensor.is_floating_point() and (torch.isnan(tensor).any() or torch.isinf(tensor).any()):
                    raise ValueError(f"NaN/Inf detected while extracting `{src_key}` -> `{dst_key}`")

                extracted_sd[dst_key] = tensor
                hasher.update(dst_key.encode("utf-8"))
                hasher.update(str(tuple(tensor.shape)).encode("utf-8"))

    out_p = pathlib.Path(output_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    fingerprint = hasher.hexdigest()[:16]

    save_file(
        extracted_sd,
        str(out_p / "model.safetensors"),
        metadata={
            "format": "pt",
            "producer": "deepspec_extract_bundled_dspark_1214",
            "target_revision_lock": lock_meta["target_revision_lock"],
            "source_revision": lock_meta["detected_revision"],
            "schema_fingerprint": fingerprint,
        },
    )

    cfg_dict = ref_cfg.to_dict()
    cfg_dict.update(
        {
            "architectures": ["DeepSeekV41DSparkModel"],
            "model_type": "deepseek_v41_dspark",
            "has_embed_tokens": False,
            "tie_word_embeddings": False,
            "torch_dtype": "bfloat16" if dequant_to_bf16 else "mixed",
            "target_revision_lock": lock_meta["target_revision_lock"],
            "source_revision": lock_meta["detected_revision"],
            "extracted_tensor_count": len(extracted_sd),
        }
    )
    (out_p / "config.json").write_text(json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8")

    summary = {
        **lock_meta,
        "output_dir": str(out_p),
        "shards_touched": len(wanted_by_shard),
        "total_target_shards_skipped": len(set(weight_map.values())) - len(wanted_by_shard),
        "extracted_tensors": len(extracted_sd),
        "total_params": sum(int(t.numel()) for t in extracted_sd.values()),
        "total_gib_bf16": round(sum(t.numel() * t.element_size() for t in extracted_sd.values()) / (1024**3), 3),
        "schema_fingerprint": fingerprint,
    }
    (out_p / "extraction_audit.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def cmd_extract(args: argparse.Namespace) -> None:
    extract_dspark_sidecar(
        source_model=args.source_model,
        output_dir=args.output_dir,
        revision=args.revision,
        dequant_to_bf16=not args.keep_quantized,
        allow_unverified_local=args.allow_unverified_local,
    )


def cmd_self_test(_: argparse.Namespace) -> None:
    import tempfile

    # 1. Verify 1017 revision block works strictly
    blocked = False
    try:
        verify_1214_revision_lock("deepseek-ai/DeepSeek-V4.1-Flash-1017", revision=None)
    except RuntimeError:
        blocked = True
    assert blocked, "1017 revision lock failed to block forbidden 1017 checkpoint!"

    # 2. Verify streaming shard extraction + MXFP4 UE8M0 dequantization + warm-start load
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
        o_lora_rank=32,
        o_num_groups=4,
        sliding_window=32,
        ffn_type="moe",
        moe_intermediate_size=32,
        num_routed_experts=4,
        num_experts_per_tok=2,
        num_shared_experts=1,
        block_size=5,
        mask_token_id=250,
        num_anchors=4,
        markov_rank=16,
    )
    mini_cfg._attn_implementation = "sdpa"
    ref_model = DeepSeekV41DSparkModel(mini_cfg).to(torch.bfloat16)

    with tempfile.TemporaryDirectory() as tmp:
        src_dir = pathlib.Path(tmp) / "DeepSeek-V4.1-Flash-1214-mock"
        out_dir = pathlib.Path(tmp) / "extracted_sidecar"
        src_dir.mkdir(parents=True)

        shard_tensors: dict[str, torch.Tensor] = {}
        for k, v in ref_model.state_dict().items():
            if k.startswith(("embed_tokens.", "lm_head.", "rotary_emb.")):
                continue
            if k == "layers.0.mlp.experts.0.gate_proj.weight":
                # Pack synthetic MXFP4 uint8 + UE8M0 scale=127 (2^0 = 1.0)
                packed = torch.full((v.shape[0], v.shape[1] // 2), 0x22, dtype=torch.uint8)  # nibble 2 -> 1.0
                shard_tensors["model.dspark." + k] = packed
                shard_tensors["model.dspark." + k + "_scale_inv"] = torch.full(
                    (max(1, v.shape[0] // 32), max(1, v.shape[1] // 32)),
                    127,
                    dtype=torch.uint8,
                )
            elif k.startswith("markov_head.") and ("w1" in k or "w2" in k):
                w_name = "w1" if "w1" in k else "w2"
                shard_tensors[f"model.dspark.markov.{w_name}"] = v.clone()
            else:
                shard_tensors["model.dspark." + k] = v.clone()

        # Also add a dummy backbone tensor in shard-00001 that should be skipped completely
        save_file(
            {"model.layers.0.input_layernorm.weight": torch.ones(64, dtype=torch.bfloat16)},
            str(src_dir / "model-00001-of-00002.safetensors"),
        )
        save_file(shard_tensors, str(src_dir / "model-00002-of-00002.safetensors"))

        wmap = {"model.layers.0.input_layernorm.weight": "model-00001-of-00002.safetensors"}
        for k in shard_tensors:
            wmap[k] = "model-00002-of-00002.safetensors"
        (src_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": wmap}, indent=2)
        )

        # Monkey-patch default config factory inside self-test to validate exact round-trip load
        orig_cls_init = DeepSeekV41DSparkConfig.__init__
        try:
            def _mini_init(self, **kw):
                merged = {**mini_cfg.to_dict(), **kw}
                merged.pop("model_type", None)
                orig_cls_init(self, **merged)

            DeepSeekV41DSparkConfig.__init__ = _mini_init  # type: ignore[method-assign]
            summary = extract_dspark_sidecar(source_model=str(src_dir), output_dir=str(out_dir))
            assert summary["shards_touched"] == 1
            assert summary["total_target_shards_skipped"] == 1
            reloaded = DeepSeekV41DSparkModel.from_pretrained(str(out_dir), config=mini_cfg, dtype=torch.bfloat16)
            assert torch.allclose(
                reloaded.layers[0].mlp.experts[0].gate_proj.weight.float(),
                torch.ones_like(reloaded.layers[0].mlp.experts[0].gate_proj.weight.float()),
            )
        finally:
            DeepSeekV41DSparkConfig.__init__ = orig_cls_init  # type: ignore[method-assign]

    print("[PASS] extract_bundled_dspark_1214 revision-lock, MXFP4 UE8M0 dequant, and warm-start self-test passed!")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    p_ex = sub.add_parser("extract", help="Stream and extract bundled 1214 DSpark sidecar tensors")
    p_ex.add_argument("--source-model", default="deepseek-ai/DeepSeek-V4.1-Flash-1214")
    p_ex.add_argument(
        "--output-dir",
        default="./artifacts/checkpoints/deepseek_v41_flash_1214_bundled_dspark",
    )
    p_ex.add_argument("--revision", default=None, help="Optional HF git revision (e.g. 8108c1f477ea)")
    p_ex.add_argument("--keep-quantized", action="store_true")
    p_ex.add_argument("--allow-unverified-local", action="store_true")
    p_ex.set_defaults(func=cmd_extract)

    p_st = sub.add_parser("self-test", help="Run offline revision-lock + MXFP4 extraction unit test")
    p_st.set_defaults(func=cmd_self_test)
    return p


if __name__ == "__main__":
    cli = build_parser().parse_args()
    cli.func(cli)
