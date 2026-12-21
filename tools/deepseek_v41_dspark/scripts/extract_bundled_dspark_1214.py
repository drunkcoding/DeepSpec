#!/usr/bin/env python3
"""
Exact 48-Shard `mtp.0..2` (`2,401`-Key, `512`-Row KV ABI) Extractor & Revision-Lock Auditor
for `deepseek-ai/DeepSeek-V4.1-Flash-1214`.

Maps DeepSeek's native `inference/model.py` `mtp.*` namespace (`shards 44-46`) 1-to-1 onto
`DeepSeekV41DSparkModel`:
  - `mtp.{0..2}.attn.{wq_a, q_norm, wq_b, wkv [512,5120], kv_norm, wo_a [8192,4096], wo_b [5120,8192], attn_sink [64]}`
  - `mtp.{0..2}.ffn.{gate.{weight,bias,bias_vl}, experts.[0..127].{w1,w2,w3}, shared_experts.{w1,w2,w3}}`
  - `mtp.{0..2}.{attn_norm, ffn_norm, hc_attn_{fn,base,scale}, hc_ffn_{fn,base,scale}}`
  - `mtp.0.main_proj.weight [5120,15360]`, `mtp.0.main_norm.weight [5120]`, `mtp.2.norm.weight [5120]`
  - `mtp.2.markov_head.embed.weight` -> `markov_head.markov_w1.weight`, `mtp.2.markov_head.head.weight` -> `markov_head.markov_w2.weight`
  - `mtp.2.confidence_head.proj.weight` (`[1, 5376]`) -> `confidence_head.proj.weight`

Also writes `mtp_shard_manifest.json` recording the exact upstream shard filenames (`shards 44-46`)
and key ownership so:
  - **Path 1 (`path1_frozen_expert_mtp.py`)** copies the untouched `I8 + E8M0` MXFP4 routed expert
    tensors bit-for-bit (`max|delta| = 0`) while re-quantizing only the fine-tuned FP8/BF16/F32 dense
    & head tensors; and
  - **Path 2 (`path2_full_mxfp4_mtp.py`)** repacks all fine-tuned `3 x 128` routed experts into
    native MXFP4 (`I8` low-nibble=even + `E8M0` per-32 scale) alongside `32x32` `E8M0` FP8 dense blocks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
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
SCALE_SUFFIXES = (".scale", "_scale_inv", ".weight_scale", ".scale_inv", ".input_scale")

# DeepSeek convert.py E2M1 table: sign in bit 3 (0x08), magnitude index in bits 0..2 (0x07),
# LOW nibble = even element (2j), HIGH nibble = odd element (2j + 1).
MXFP4_E2M1_LUT = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)

# Exact mapping from published `mtp.*` (and fallback `dspark.*`) keys to `DeepSeekV41DSparkModel`
MTP_KEY_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    # Real 1214 nested draft globals (`mtp.0.{main_proj,main_norm}.*`, `mtp.2.{norm,markov_head,confidence_head}.*`)
    # MUST precede the generic `mtp.N.* -> layers.N.*` rule below.
    (re.compile(r"^(?:model\.)?mtp\.0\.main_proj\.(.*)$"), r"main_proj.\1"),
    (re.compile(r"^(?:model\.)?mtp\.0\.main_norm\.(.*)$"), r"main_norm.\1"),
    (re.compile(r"^(?:model\.)?mtp\.2\.norm\.(.*)$"), r"norm.\1"),
    (re.compile(r"^(?:model\.)?mtp\.2\.markov_head\.embed\.weight$"), "markov_head.markov_w1.weight"),
    (re.compile(r"^(?:model\.)?mtp\.2\.markov_head\.head\.weight$"), "markov_head.markov_w2.weight"),
    (re.compile(r"^(?:model\.)?mtp\.2\.confidence_head\.(.*)$"), r"confidence_head.\1"),
    # mHC parameters: `mtp.N.hc_{attn,ffn}_{fn,base,scale}` -> `layers.N.hc_{attn,ffn}.{fn,base,scale}`
    (re.compile(r"^(?:model\.)?mtp\.([0-2])\.hc_(attn|ffn)_(fn|base|scale)$"), r"layers.\1.hc_\2.\3"),
    # Layer attention, FFN, and layer norms: `mtp.N.<rest>` -> `layers.N.<rest>`
    (re.compile(r"^(?:model\.)?mtp\.([0-2])\.(.*)$"), r"layers.\1.\2"),
    # Legacy flat draft globals on `mtp.*`
    (re.compile(r"^(?:model\.)?mtp\.(main_proj|main_norm|norm)\.(.*)$"), r"\1.\2"),
    # Legacy Markov head aliases: `mtp.markov_head.{embed,head}.weight` -> `markov_head.markov_{w1,w2}.weight`
    (re.compile(r"^(?:model\.)?mtp\.markov_head\.embed\.weight$"), "markov_head.markov_w1.weight"),
    (re.compile(r"^(?:model\.)?mtp\.markov_head\.head\.weight$"), "markov_head.markov_w2.weight"),
    (re.compile(r"^(?:model\.)?mtp\.markov_head\.(?:markov_)?(w1|w2)(?:\.weight)?$"), r"markov_head.markov_\1.weight"),
    # Legacy confidence head: `mtp.confidence_head.proj.weight` (`[1, 5376]`)
    (re.compile(r"^(?:model\.)?mtp\.confidence_head\.(.*)$"), r"confidence_head.\1"),
    # Alternate `dspark.*` aliases for test mocks
    (re.compile(r"^(?:model\.)?dspark\.layers\.([0-2])\.hc_(attn|ffn)_(fn|base|scale)$"), r"layers.\1.hc_\2.\3"),
    (re.compile(r"^(?:model\.)?dspark\.layers\.([0-2])\.(.*)$"), r"layers.\1.\2"),
    (re.compile(r"^(?:model\.)?dspark\.(main_proj|main_norm|norm)\.(.*)$"), r"\1.\2"),
    (re.compile(r"^(?:model\.)?dspark\.fc\.(.*)$"), r"main_proj.\1"),
    (re.compile(r"^(?:model\.)?dspark\.hidden_norm\.(.*)$"), r"main_norm.\1"),
    (re.compile(r"^(?:model\.)?dspark\.markov\.(?:markov_)?(w1|w2)(?:\.weight)?$"), r"markov_head.markov_\1.weight"),
    (re.compile(r"^(?:model\.)?dspark\.markov_head\.embed\.weight$"), "markov_head.markov_w1.weight"),
    (re.compile(r"^(?:model\.)?dspark\.markov_head\.head\.weight$"), "markov_head.markov_w2.weight"),
    (re.compile(r"^(?:model\.)?dspark\.confidence_head\.(.*)$"), r"confidence_head.\1"),
)

DEEPSPEC_TO_MTP_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^layers\.([0-2])\.hc_(attn|ffn)\.(fn|base|scale)$"), r"mtp.\1.hc_\2_\3"),
    (re.compile(r"^layers\.([0-2])\.(.*)$"), r"mtp.\1.\2"),
    (re.compile(r"^main_proj\.(.*)$"), r"mtp.0.main_proj.\1"),
    (re.compile(r"^main_norm\.(.*)$"), r"mtp.0.main_norm.\1"),
    (re.compile(r"^norm\.(.*)$"), r"mtp.2.norm.\1"),
    (re.compile(r"^markov_head\.markov_w1\.weight$"), "mtp.2.markov_head.embed.weight"),
    (re.compile(r"^markov_head\.markov_w2\.weight$"), "mtp.2.markov_head.head.weight"),
    (re.compile(r"^confidence_head\.(.*)$"), r"mtp.2.confidence_head.\1"),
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
                "DeepSeek-V4.1-Flash-1017 MTP/DSpark weights MUST NOT be paired with 1214 due to RL and "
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
    if src_key.endswith(SCALE_SUFFIXES):
        return None
    for pattern, repl in MTP_KEY_RULES:
        if pattern.match(src_key):
            return pattern.sub(repl, src_key)
    return None


def map_deepspec_key_to_mtp(dst_key: str) -> str:
    for pattern, repl in DEEPSPEC_TO_MTP_RULES:
        if pattern.match(dst_key):
            return pattern.sub(repl, dst_key)
    raise KeyError(f"Cannot map DeepSpec key `{dst_key}` back to `mtp.*` namespace")


# Hardcoded real 1214 nested six names (NOT generated from the reverse map) -> DeepSpec keys
HARDCODED_1214_KEY_MAP: tuple[tuple[str, str], ...] = (
    ("mtp.0.main_proj.weight", "main_proj.weight"),
    ("mtp.0.main_norm.weight", "main_norm.weight"),
    ("mtp.2.norm.weight", "norm.weight"),
    ("mtp.2.markov_head.embed.weight", "markov_head.markov_w1.weight"),
    ("mtp.2.markov_head.head.weight", "markov_head.markov_w2.weight"),
    ("mtp.2.confidence_head.proj.weight", "confidence_head.proj.weight"),
)

HARDCODED_LEGACY_ALIASES: tuple[tuple[str, str], ...] = (
    ("mtp.main_proj.weight", "main_proj.weight"),
    ("mtp.main_norm.weight", "main_norm.weight"),
    ("mtp.norm.weight", "norm.weight"),
    ("mtp.markov_head.embed.weight", "markov_head.markov_w1.weight"),
    ("mtp.markov_head.head.weight", "markov_head.markov_w2.weight"),
    ("mtp.markov_head.markov_w1.weight", "markov_head.markov_w1.weight"),
    ("mtp.confidence_head.proj.weight", "confidence_head.proj.weight"),
    ("mtp.1.attn.wkv.weight", "layers.1.attn.wkv.weight"),
    ("mtp.0.hc_attn_fn", "layers.0.hc_attn.fn"),
)


def validate_key_mapping_rules() -> None:
    for src, dst in HARDCODED_1214_KEY_MAP:
        assert map_source_key_to_deepspec(src) == dst, (src, map_source_key_to_deepspec(src), dst)
        assert map_source_key_to_deepspec("model." + src) == dst, (src, "model-prefixed")
        assert map_deepspec_key_to_mtp(dst) == src, (dst, map_deepspec_key_to_mtp(dst), src)
    for src, dst in HARDCODED_LEGACY_ALIASES:
        assert map_source_key_to_deepspec(src) == dst, (src, map_source_key_to_deepspec(src), dst)
        assert map_source_key_to_deepspec("model." + src) == dst, (src, "model-prefixed")
    # Scale tensors remain excluded from source->DeepSpec mapping
    for scale_key in (
        "mtp.0.main_proj.weight_scale",
        "mtp.0.main_proj.scale",
        "mtp.2.confidence_head.proj.weight_scale",
        "mtp.0.attn.wkv.scale",
        "mtp.0.attn.wkv.weight_scale_inv",
    ):
        assert map_source_key_to_deepspec(scale_key) is None, scale_key


def decode_ue8m0_scales(raw_scale: torch.Tensor) -> torch.Tensor:
    """Decode `F8_E8M0` / `uint8` / `int8` unsigned biased-127 power-of-two exponent scales (`2^(e - 127)`).

    Native `float8_e8m0fnu` scales are reinterpreted byte-for-byte (NOT numerically cast to float),
    so the stored exponent byte `e` always maps to `2^(e - 127)`.
    """
    is_native_e8m0 = hasattr(torch, "float8_e8m0fnu") and raw_scale.dtype == torch.float8_e8m0fnu
    if raw_scale.dtype in (torch.uint8, torch.int8) or is_native_e8m0:
        u8 = raw_scale.contiguous().view(torch.uint8)
        exp = u8.to(torch.int32) - 127
        return torch.ldexp(torch.ones_like(exp, dtype=torch.float32), exp)
    return raw_scale.float()


def scale_bytes_like_original(sc_u8: torch.Tensor, orig_scale: torch.Tensor) -> torch.Tensor:
    """Store UE8M0 exponent bytes in `orig_scale`'s dtype preserving the exact bit pattern.

    Upstream `1214` scales are one-byte (`uint8`, `int8`, or native `float8_e8m0fnu`); a numeric
    `.to()` cast would corrupt native E8M0 / signed bytes. For one-byte dtypes the bytes are
    reinterpreted with a contiguous `.view()` and verified by a byte roundtrip.
    """
    raw = sc_u8.to(torch.uint8).contiguous()
    if tuple(raw.shape) != tuple(orig_scale.shape):
        raise ValueError(
            f"UE8M0 scale shape mismatch: quantized {tuple(raw.shape)} vs upstream {tuple(orig_scale.shape)}"
        )
    orig_dtype = orig_scale.dtype
    is_native_e8m0 = hasattr(torch, "float8_e8m0fnu") and orig_dtype == torch.float8_e8m0fnu
    if orig_dtype in (torch.uint8, torch.int8) or is_native_e8m0:
        out = raw.view(orig_dtype).contiguous()
        if not torch.equal(out.contiguous().view(torch.uint8), raw):
            raise AssertionError("UE8M0 scale byte roundtrip failed")
        return out
    if orig_dtype in (torch.float32, torch.float16, torch.bfloat16):
        # Wider-than-byte floating scale: decode the UE8M0 bytes into real `2^(e-127)` values
        # instead of numerically casting the raw exponent bytes.
        return decode_ue8m0_scales(raw).to(dtype=orig_dtype)
    raise TypeError(f"Unsupported upstream scale dtype: {orig_dtype}")


FP32_STATE_KEY_RE = re.compile(
    r"^(?:layers\.\d+\.hc_(?:attn|ffn)\.(?:fn|base|scale)|"
    r"layers\.\d+\.attn\.attn_sink|"
    r"layers\.\d+\.ffn\.gate\.bias(?:_vl)?)$"
)


def is_true_fp32_state_key(dst_key: str) -> bool:
    """`1214` stores ONLY mHC (`hc_{attn,ffn}_{fn,base,scale}`), `attn_sink`, and router
    `gate.bias` / `gate.bias_vl` as FP32; every other tensor is BF16 (or quantized)."""
    return FP32_STATE_KEY_RE.match(dst_key) is not None


def encode_ue8m0_scales(amax_blocks: torch.Tensor, max_repr: float) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute exact DeepSeek `UE8M0` power-of-two block scale bytes (`uint8` `e + 127`) and FP32
    scale tensor `2^e` as the smallest power of two `>= amax / max_repr` (zero clipping).
    """
    safe = amax_blocks.float().clamp_min(2.0**-126)
    exp = torch.ceil(torch.log2(safe / float(max_repr))).clamp(-127.0, 127.0)
    u8 = (exp.to(torch.int32) + 127).clamp(0, 254).to(torch.uint8)
    scale_f32 = torch.ldexp(torch.ones_like(safe, dtype=torch.float32), u8.to(torch.int32) - 127)
    return u8.contiguous(), scale_f32


def quantize_fp8_block32_ue8m0(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Quantize `[N, K]` BF16 linear weight into published `1214` FP8 `32x32` block format:
      - `weight`: `float8_e4m3fn` `[N, K]`
      - `scale`:  `uint8` (`UE8M0`) `[N // 32, K // 32]`
    """
    n_rows, k_cols = w_bf16.shape
    if n_rows % 32 != 0 or k_cols % 32 != 0:
        raise ValueError(f"32x32 UE8M0 FP8 requires dims divisible by 32, got {w_bf16.shape}")
    wf = w_bf16.float().view(n_rows // 32, 32, k_cols // 32, 32)
    amax = wf.abs().amax(dim=(1, 3))
    u8_scale, scale_f32 = encode_ue8m0_scales(amax, max_repr=448.0)
    q = (wf / scale_f32[:, None, :, None]).clamp(-448.0, 448.0).reshape(n_rows, k_cols).to(torch.float8_e4m3fn)
    return q.contiguous(), u8_scale


def quantize_mxfp4_block32_ue8m0_i8(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Quantize `[N, K]` BF16 routed-expert weight into published `1214` MXFP4 `convert.py` format:
      - `weight`: `int8` (`I8`) `[N, K // 2]` (LOW nibble = even element `2j`, HIGH nibble = odd `2j+1`, sign bit 3)
      - `scale`:  `uint8` (`UE8M0`) `[N, K // 32]`
    """
    n_rows, k_cols = w_bf16.shape
    if k_cols % 32 != 0:
        raise ValueError(f"MXFP4 1x32 UE8M0 requires K divisible by 32, got {w_bf16.shape}")
    wf = w_bf16.float().view(n_rows, k_cols // 32, 32)
    amax = wf.abs().amax(dim=-1)
    u8_scale, scale_f32 = encode_ue8m0_scales(amax, max_repr=6.0)
    scaled = (wf / scale_f32.unsqueeze(-1)).clamp(-6.0, 6.0).reshape(n_rows, k_cols)

    grid = MXFP4_E2M1_LUT.to(scaled.device)
    diffs = (scaled.abs().unsqueeze(-1) - grid).abs()
    # Ties toward zero: `argmin` on ascending `MXFP4_E2M1_LUT` naturally picks the smaller magnitude on exact ties!
    mag_idx = torch.argmin(diffs, dim=-1).to(torch.uint8)
    sign_bit = torch.where(
        scaled < 0.0,
        torch.tensor(0x08, device=scaled.device, dtype=torch.uint8),
        torch.tensor(0x00, device=scaled.device, dtype=torch.uint8),
    )
    nibbles = (sign_bit | mag_idx).view(n_rows, k_cols // 2, 2)
    packed_u8 = (nibbles[..., 0] & 0x0F) | ((nibbles[..., 1] & 0x0F) << 4)
    return packed_u8.view(torch.int8).contiguous(), u8_scale


def dequantize_tensor_for_model(
    weight: torch.Tensor,
    scale_tensor: torch.Tensor | None,
    *,
    target_dtype: torch.dtype,
    expected_shape: tuple[int, ...] | None = None,
) -> torch.Tensor:
    """
    Dequantize published `1214` tensors while preserving exact F32 dtype on `hc_*`, `attn_sink`,
    `gate.bias`, and `gate.bias_vl`, and BF16 on projections/norms/heads.
    """
    if target_dtype == torch.float32 and weight.dtype in (torch.float32, torch.bfloat16, torch.float16):
        return weight.float().contiguous()
    if weight.dtype == torch.bfloat16 and target_dtype == torch.bfloat16:
        return weight.contiguous()
    if weight.dtype in (torch.float16, torch.float32):
        return weight.to(target_dtype).contiguous()

    # FP8 (`float8_e4m3fn`) with `32x32` `UE8M0` `.scale`
    if hasattr(torch, "float8_e4m3fn") and weight.dtype == torch.float8_e4m3fn:
        wf = weight.float()
        if scale_tensor is not None:
            sc = decode_ue8m0_scales(scale_tensor)
            if wf.ndim == 2 and sc.ndim == 2 and sc.shape != wf.shape:
                bh = (wf.shape[0] + sc.shape[0] - 1) // sc.shape[0]
                bw = (wf.shape[1] + sc.shape[1] - 1) // sc.shape[1]
                sc = sc.repeat_interleave(bh, dim=0)[: wf.shape[0], :].repeat_interleave(bw, dim=1)[:, : wf.shape[1]]
            wf = wf * sc
        return wf.to(target_dtype).contiguous()

    # Packed MXFP4 (`int8` or `uint8`, 2 E2M1 nibbles per byte; MUST view as unsigned `uint8` before `>> 4`!)
    if weight.dtype in (torch.int8, torch.uint8):
        u8 = weight.view(torch.uint8)
        low = u8 & 0x0F
        high = (u8 >> 4) & 0x0F
        nibbles = torch.stack([low, high], dim=-1).reshape(*u8.shape[:-1], u8.shape[-1] * 2)
        signs = torch.where((nibbles & 0x08) != 0, -1.0, 1.0)
        mags = MXFP4_E2M1_LUT.to(u8.device)[(nibbles & 0x07).long()]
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
        return wf.to(target_dtype).contiguous()

    return weight.to(target_dtype).contiguous()


def find_companion_scale_key(src_key: str, available_keys: set[str]) -> str | None:
    stem = src_key[: -len(".weight")] if src_key.endswith(".weight") else src_key
    for cand in (
        f"{stem}.scale",
        f"{src_key}.scale",
        f"{src_key}_scale_inv",
        f"{stem}.weight_scale",
        f"{stem}.scale_inv",
    ):
        if cand in available_keys:
            return cand
    return None


def extract_dspark_sidecar(
    *,
    source_model: str,
    output_dir: str,
    block_size: int = 5,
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

    wanted_by_shard: dict[str, list[tuple[str, str]]] = {}
    all_mtp_keys_by_shard: dict[str, list[str]] = {}
    mapped_src_by_dst: dict[str, str] = {}
    for src_key, shard_name in weight_map.items():
        if src_key.startswith(("mtp.", "model.mtp.", "dspark.", "model.dspark.")):
            all_mtp_keys_by_shard.setdefault(shard_name, []).append(src_key)
        dst_key = map_source_key_to_deepspec(src_key)
        if dst_key is not None:
            prev_src = mapped_src_by_dst.get(dst_key)
            if prev_src is not None:
                raise RuntimeError(
                    f"Duplicate mapped key `{dst_key}`: both `{prev_src}` and `{src_key}` map to it"
                )
            mapped_src_by_dst[dst_key] = src_key
            wanted_by_shard.setdefault(shard_name, []).append((src_key, dst_key))

    if not wanted_by_shard:
        raise RuntimeError(f"No `mtp.*` / `dspark.*` tensors found in `{index_path}` ({len(weight_map):,} keys).")

    ref_cfg = DeepSeekV41DSparkConfig(block_size=int(block_size))
    ref_shapes: dict[str, tuple[int, ...]] = {}
    ref_dtypes: dict[str, torch.dtype] = {}
    with torch.device("meta"):
        meta_model = DeepSeekV41DSparkModel(ref_cfg)
        for k, v in meta_model.state_dict().items():
            ref_shapes[k] = tuple(v.shape)
            # The meta model is built under the default dtype (float32), so `v.dtype` is float32
            # for every weight; derive the target dtype explicitly instead.
            ref_dtypes[k] = torch.float32 if is_true_fp32_state_key(k) else torch.bfloat16

    expected_dst_keys = {
        k for k in ref_shapes if not k.startswith(("embed_tokens.", "lm_head."))
    }

    extracted_sd: dict[str, torch.Tensor] = {}
    key_provenance: dict[str, dict[str, Any]] = {}
    hasher = hashlib.sha256()

    for shard_name in sorted(wanted_by_shard):
        shard_path = _resolve_file(source_model, shard_name, revision=revision)
        with safe_open(shard_path, framework="pt", device="cpu") as sf:
            shard_keys = set(sf.keys())
            for src_key, dst_key in wanted_by_shard[shard_name]:
                raw_t = sf.get_tensor(src_key)
                scale_key = find_companion_scale_key(src_key, shard_keys)
                scale_t = sf.get_tensor(scale_key) if scale_key is not None else None

                exp_shape = ref_shapes.get(dst_key)
                tgt_dtype = ref_dtypes.get(dst_key, torch.bfloat16)
                tensor = (
                    dequantize_tensor_for_model(
                        raw_t,
                        scale_t,
                        target_dtype=tgt_dtype,
                        expected_shape=exp_shape,
                    )
                    if dequant_to_bf16
                    else raw_t.contiguous()
                )
                if exp_shape is not None and tuple(tensor.shape) != exp_shape:
                    raise ValueError(
                        f"ABI Shape Mismatch on `{src_key}` -> `{dst_key}`: got {tuple(tensor.shape)}, expected {exp_shape}"
                    )
                if tensor.is_floating_point() and (torch.isnan(tensor).any() or torch.isinf(tensor).any()):
                    raise ValueError(f"NaN/Inf detected while extracting `{src_key}` -> `{dst_key}`")

                extracted_sd[dst_key] = tensor
                key_provenance[dst_key] = {
                    "src_key": src_key,
                    "scale_key": scale_key,
                    "shard_file": shard_name,
                    "orig_dtype": str(raw_t.dtype),
                    "orig_shape": list(raw_t.shape),
                }
                hasher.update(dst_key.encode("utf-8"))
                hasher.update(str(tuple(tensor.shape)).encode("utf-8"))

    got_dst_keys = set(extracted_sd.keys())
    if got_dst_keys != expected_dst_keys:
        missing = sorted(expected_dst_keys - got_dst_keys)
        extra = sorted(got_dst_keys - expected_dst_keys)
        raise RuntimeError(
            "Extracted key set does not match expected `1214` MTP state-dict key set: "
            f"missing={missing[:8]} ({len(missing)}), extra={extra[:8]} ({len(extra)})"
        )

    out_p = pathlib.Path(output_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    fingerprint = hasher.hexdigest()[:16]

    save_file(
        extracted_sd,
        str(out_p / "model.safetensors"),
        metadata={
            "format": "pt",
            "producer": "deepspec_extract_bundled_mtp_512_1214",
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
            "torch_dtype": "bfloat16",
            "target_revision_lock": lock_meta["target_revision_lock"],
            "source_revision": lock_meta["detected_revision"],
            "extracted_tensor_count": len(extracted_sd),
        }
    )
    (out_p / "config.json").write_text(json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8")

    shard_manifest = {
        **lock_meta,
        "mtp_shards": {s: sorted(ks) for s, ks in sorted(all_mtp_keys_by_shard.items())},
        "key_provenance": key_provenance,
    }
    (out_p / "mtp_shard_manifest.json").write_text(json.dumps(shard_manifest, indent=2) + "\n", encoding="utf-8")

    summary = {
        **lock_meta,
        "output_dir": str(out_p),
        "dspark_block_size": int(block_size),
        "wkv_rows": int(ref_cfg.kv_latent_dim),
        "shards_touched": len(wanted_by_shard),
        "total_mtp_index_keys": sum(len(v) for v in all_mtp_keys_by_shard.values()),
        "extracted_tensors": len(extracted_sd),
        "total_params": sum(int(t.numel()) for t in extracted_sd.values()),
        "total_gib": round(sum(t.numel() * t.element_size() for t in extracted_sd.values()) / (1024**3), 3),
        "schema_fingerprint": fingerprint,
    }
    (out_p / "extraction_audit.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def cmd_extract(args: argparse.Namespace) -> None:
    extract_dspark_sidecar(
        source_model=args.source_model,
        output_dir=args.output_dir,
        block_size=args.block_size,
        revision=args.revision,
        dequant_to_bf16=not args.keep_quantized,
        allow_unverified_local=args.allow_unverified_local,
    )


def cmd_self_test(_: argparse.Namespace) -> None:
    import tempfile

    validate_key_mapping_rules()

    # UE8M0 scale byte preservation (uint8/int8 and native F8_E8M0 when available)
    raw_bytes = torch.tensor([127, 128, 126, 254], dtype=torch.uint8)
    expected_scales = torch.ldexp(torch.ones(4, dtype=torch.float32), raw_bytes.to(torch.int32) - 127)
    assert torch.equal(decode_ue8m0_scales(raw_bytes), expected_scales)
    for scale_dtype in (torch.uint8, torch.int8):
        stored = scale_bytes_like_original(raw_bytes, torch.empty(4, dtype=scale_dtype))
        assert stored.dtype == scale_dtype
        assert torch.equal(stored.contiguous().view(torch.uint8), raw_bytes)
        assert torch.equal(decode_ue8m0_scales(stored), expected_scales)
    if hasattr(torch, "float8_e8m0fnu"):
        native = scale_bytes_like_original(raw_bytes, torch.empty(4, dtype=torch.float8_e8m0fnu))
        assert native.dtype == torch.float8_e8m0fnu
        assert torch.equal(native.contiguous().view(torch.uint8), raw_bytes)
        assert torch.equal(decode_ue8m0_scales(native), expected_scales)

    # Wider-than-byte floating scales must store the decoded `2^(e-127)` values, not raw bytes.
    small_bytes = torch.tensor([127, 128, 126], dtype=torch.uint8)  # 1.0, 2.0, 0.5
    small_scales = torch.tensor([1.0, 2.0, 0.5], dtype=torch.float32)
    for float_dtype in (torch.float32, torch.float16, torch.bfloat16):
        f_scale = scale_bytes_like_original(small_bytes, torch.empty(3, dtype=float_dtype))
        assert f_scale.dtype == float_dtype
        assert torch.equal(f_scale, small_scales.to(float_dtype))

    blocked = False
    try:
        verify_1214_revision_lock("deepseek-ai/DeepSeek-V4.1-Flash-1017", revision=None)
    except RuntimeError:
        blocked = True
    assert blocked, "1017 revision lock failed!"

    # Test exact 512-row ABI (`kv_latent_dim = 64`, `qk_rope_head_dim = 16` inside 64 -> `wkv` has 64 rows, NOT 80!)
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
        block_size=8,  # Test extended horizon 8 directly!
        mask_token_id=250,
        num_anchors=4,
        markov_rank=16,
        confidence_head_type="linear",
    )
    ref_model = DeepSeekV41DSparkModel(mini_cfg).to(torch.bfloat16)
    # Keep F32 parameters/buffers in F32 (true FP32 state: hc_*, attn_sink, gate.bias/bias_vl)
    for name, p in ref_model.named_parameters():
        if is_true_fp32_state_key(name):
            p.data = p.data.float()
    for name, buf in ref_model.named_buffers():
        if is_true_fp32_state_key(name):
            buf.data = buf.data.float()

    with tempfile.TemporaryDirectory() as tmp:
        src_dir = pathlib.Path(tmp) / "DeepSeek-V4.1-Flash-1214-mock"
        out_dir = pathlib.Path(tmp) / "extracted_mtp_512"
        src_dir.mkdir(parents=True)

        shard_tensors: dict[str, torch.Tensor] = {}
        for dst_k, v in ref_model.state_dict().items():
            if dst_k.startswith(("embed_tokens.", "lm_head.", "rotary_emb.")):
                continue
            mtp_k = map_deepspec_key_to_mtp(dst_k)
            if ".experts." in mtp_k and mtp_k.endswith(".weight"):
                q_i8, sc_u8 = quantize_mxfp4_block32_ue8m0_i8(v.bfloat16())
                shard_tensors[mtp_k] = q_i8
                shard_tensors[mtp_k[: -len(".weight")] + ".scale"] = sc_u8
            elif any(x in mtp_k for x in (".wq_a.", ".wq_b.", ".wkv.", ".wo_a.", ".wo_b.", ".main_proj.", ".shared_experts.")):
                q_fp8, sc_u8 = quantize_fp8_block32_ue8m0(v.bfloat16())
                shard_tensors[mtp_k] = q_fp8
                shard_tensors[mtp_k[: -len(".weight")] + ".scale"] = sc_u8
            else:
                shard_tensors[mtp_k] = v.clone()

        save_file({"layers.0.attn_norm.weight": torch.ones(64, dtype=torch.bfloat16)}, str(src_dir / "model-00001-of-00048.safetensors"))
        save_file(shard_tensors, str(src_dir / "model-00044-of-00048.safetensors"))

        wmap = {"layers.0.attn_norm.weight": "model-00001-of-00048.safetensors"}
        for k in shard_tensors:
            wmap[k] = "model-00044-of-00048.safetensors"
        (src_dir / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wmap}, indent=2))

        orig_init = DeepSeekV41DSparkConfig.__init__
        try:
            def _mini_init(self, **kw):
                merged = {**mini_cfg.to_dict(), **kw}
                merged.pop("model_type", None)
                orig_init(self, **merged)

            DeepSeekV41DSparkConfig.__init__ = _mini_init  # type: ignore[method-assign]
            summary = extract_dspark_sidecar(source_model=str(src_dir), output_dir=str(out_dir), block_size=8)
            assert summary["wkv_rows"] == 64  # In-place RoPE: 64 rows, NOT 64 + 16 = 80!
            reloaded = DeepSeekV41DSparkModel.from_pretrained(str(out_dir), config=mini_cfg, dtype=torch.bfloat16)
            assert reloaded.layers[0].attn.wkv.weight.shape == (64, 64)
            assert reloaded.confidence_head.proj.weight.shape == (1, 64 + 16)

            # Target dtype must be FP32 ONLY for true FP32 state; regular weights stay BF16
            with safe_open(str(out_dir / "model.safetensors"), framework="pt") as sf_out:
                fp32_keys = 0
                for k in sf_out.keys():
                    is_f32 = is_true_fp32_state_key(k)
                    fp32_keys += int(is_f32)
                    got_dtype = sf_out.get_tensor(k).dtype
                    assert (got_dtype == torch.float32) == is_f32, (k, got_dtype)
                assert fp32_keys == 3 * 9  # hc_attn/ffn (3+3) + attn_sink + gate.bias + gate.bias_vl
                assert sf_out.get_tensor("layers.0.attn.wq_a.weight").dtype == torch.bfloat16
                assert sf_out.get_tensor("layers.0.hc_attn.fn").dtype == torch.float32
                assert sf_out.get_tensor("layers.0.attn.attn_sink").dtype == torch.float32
                assert sf_out.get_tensor("layers.0.ffn.gate.bias").dtype == torch.float32
                assert sf_out.get_tensor("layers.0.ffn.gate.bias_vl").dtype == torch.float32

            # Reject duplicate mapped keys BEFORE emitting anything
            dup_dir = pathlib.Path(tmp) / "DeepSeek-V4.1-Flash-1214-duplicate"
            dup_out = pathlib.Path(tmp) / "extracted_duplicate"
            dup_dir.mkdir()
            dup_wmap = dict(wmap)
            dup_wmap["model.mtp.0.main_proj.weight"] = "model-00044-of-00048.safetensors"
            (dup_dir / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {}, "weight_map": dup_wmap}, indent=2)
            )
            dup_rejected = False
            try:
                extract_dspark_sidecar(source_model=str(dup_dir), output_dir=str(dup_out), block_size=8)
            except RuntimeError as exc:
                dup_rejected = "Duplicate mapped key" in str(exc)
            assert dup_rejected, "duplicate mapped key was not rejected"
            assert not (dup_out / "model.safetensors").exists()

            # Reject incomplete key set BEFORE emitting anything
            missing_dir = pathlib.Path(tmp) / "DeepSeek-V4.1-Flash-1214-missing"
            missing_out = pathlib.Path(tmp) / "extracted_missing"
            missing_dir.mkdir()
            os.symlink(
                src_dir / "model-00044-of-00048.safetensors",
                missing_dir / "model-00044-of-00048.safetensors",
            )
            missing_wmap = {k: v for k, v in wmap.items() if k != "mtp.2.confidence_head.proj.weight"}
            (missing_dir / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {}, "weight_map": missing_wmap}, indent=2)
            )
            missing_rejected = False
            try:
                extract_dspark_sidecar(source_model=str(missing_dir), output_dir=str(missing_out), block_size=8)
            except RuntimeError as exc:
                missing_rejected = "does not match expected" in str(exc)
            assert missing_rejected, "missing expected key was not rejected"
            assert not (missing_out / "model.safetensors").exists()
        finally:
            DeepSeekV41DSparkConfig.__init__ = orig_init  # type: ignore[method-assign]

    print("[PASS] extract_bundled_dspark_1214 512-row `mtp.*` ABI, signed-I8 MXFP4, 32x32 FP8, and block_size=8 self-test passed!")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    p_ex = sub.add_parser("extract", help="Stream and extract bundled 1214 `mtp.0..2` tensors (512-row KV ABI)")
    p_ex.add_argument("--source-model", default="deepseek-ai/DeepSeek-V4.1-Flash-1214")
    p_ex.add_argument(
        "--output-dir",
        default="./artifacts/checkpoints/deepseek_v41_flash_1214_bundled_dspark",
    )
    p_ex.add_argument(
        "--block-size",
        type=int,
        default=5,
        help="Draft proposal horizon (5 = native 1214 horizon [6 verify rows]; 8 = extended horizon [9 verify rows])",
    )
    p_ex.add_argument("--revision", default=None)
    p_ex.add_argument("--keep-quantized", action="store_true")
    p_ex.add_argument("--allow-unverified-local", action="store_true")
    p_ex.set_defaults(func=cmd_extract)

    p_st = sub.add_parser("self-test")
    p_st.set_defaults(func=cmd_self_test)
    return p


if __name__ == "__main__":
    cli = build_parser().parse_args()
    cli.func(cli)
