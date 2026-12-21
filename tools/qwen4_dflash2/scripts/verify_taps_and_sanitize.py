#!/usr/bin/env python3
"""
Self-Contained Tap-Parity Verifier & 81-Tensor Serving Sanitizer for DeepSpec DFlash2.

Imports strictly from `deepspec.modeling.dflash2` (zero external `dflash` repo dependency).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

import torch
from torch.nn import functional as F

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

EXPECTED_TENSOR_COUNT = 81
EXPECTED_PARAM_COUNT = 395_158_784
CANONICAL_QWEN4_TARGET_LAYERS = [19, 23, 27, 31, 35]

CANONICAL_QWEN4_DFLASH2_CONFIG: dict[str, Any] = {
    "architectures": ["DFlash2DraftModel"],
    "model_type": "qwen3",
    "num_hidden_layers": 5,
    "hidden_size": 2048,
    "intermediate_size": 6144,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "hidden_act": "silu",
    "max_position_embeddings": 1048576,
    "initializer_range": 0.02,
    "rms_norm_eps": 1e-6,
    "use_cache": True,
    "tie_word_embeddings": False,
    "has_embed_tokens": False,
    "rope_theta": 10000000.0,
    "attention_bias": False,
    "attention_dropout": 0.0,
    "use_sliding_window": True,
    "sliding_window": 2048,
    "max_window_layers": 5,
    "layer_types": ["sliding_attention"] * 5,
    "is_causal": True,
    "vocab_size": 248320,
    "draft_vocab_size": 248320,
    "mask_token_id": 248077,
    "block_size": 8,
    "target_layer_ids": CANONICAL_QWEN4_TARGET_LAYERS,
    "conv_kernel_size": 2,
    "conv_group_size": 16,
    "selector_rank": 256,
    "selector_top_k": 16,
    "torch_dtype": "bfloat16",
}


def expected_dflash2_shapes(cfg: dict[str, Any]) -> dict[str, tuple[int, ...]]:
    h = int(cfg["hidden_size"])
    inter = int(cfg["intermediate_size"])
    nq = int(cfg["num_attention_heads"])
    nkv = int(cfg["num_key_value_heads"])
    hd = int(cfg["head_dim"])
    vocab = int(cfg["vocab_size"])
    n_layers = int(cfg["num_hidden_layers"])
    n_aux = len(cfg["target_layer_ids"])
    conv_k = int(cfg["conv_kernel_size"])
    conv_g = int(cfg["conv_group_size"])
    groups = h // conv_g
    rank = int(cfg["selector_rank"])

    shapes: dict[str, tuple[int, ...]] = {
        "fc.weight": (h, n_aux * h),
        "hidden_norm.weight": (h,),
        "norm.weight": (h,),
        "candidate_selector.predecessor_codebook": (vocab, rank),
        "candidate_selector.successor_codebook": (vocab, rank),
        "candidate_selector.hidden_projection.weight": (rank, h),
    }
    for i in range(n_layers):
        p = f"layers.{i}"
        shapes[f"{p}.self_attn.q_proj.weight"] = (nq * hd, h)
        shapes[f"{p}.self_attn.k_proj.weight"] = (nkv * hd, h)
        shapes[f"{p}.self_attn.v_proj.weight"] = (nkv * hd, h)
        shapes[f"{p}.self_attn.o_proj.weight"] = (h, nq * hd)
        shapes[f"{p}.self_attn.q_norm.weight"] = (hd,)
        shapes[f"{p}.self_attn.k_norm.weight"] = (hd,)
        shapes[f"{p}.mlp.gate_proj.weight"] = (inter, h)
        shapes[f"{p}.mlp.up_proj.weight"] = (inter, h)
        shapes[f"{p}.mlp.down_proj.weight"] = (h, inter)
        shapes[f"{p}.input_layernorm.weight"] = (h,)
        shapes[f"{p}.post_attention_layernorm.weight"] = (h,)
        for sub in ("attention_conv", "mlp_conv"):
            shapes[f"{p}.{sub}.base_kernel"] = (2, conv_k, h)
            shapes[f"{p}.{sub}.kernel_projection.weight"] = (2 * conv_k * groups, h)
    return shapes


def normalize_tensor_key(key: str) -> str | None:
    for wrapper in ("_orig_mod.", "draft_model.", "speculator.", "model."):
        if key.startswith(wrapper):
            key = key[len(wrapper) :]

    drop_prefixes = (
        "verifier_",
        "target_",
        "embed_tokens.",
        "lm_head.",
        "rotary_emb.",
        "confidence_head.",
    )
    if key.startswith(drop_prefixes):
        return None

    if key in (
        "candidate_selector.predecessor_codebook.weight",
        "candidate_selector.successor_codebook.weight",
    ):
        key = key[: -len(".weight")]

    return key


def sanitize_state_dict(
    raw_tensors: dict[str, torch.Tensor],
    cfg: dict[str, Any] | None = None,
    target_dtype: torch.dtype = torch.bfloat16,
    strict_qwen4_check: bool = True,
) -> dict[str, torch.Tensor]:
    cfg = {**CANONICAL_QWEN4_DFLASH2_CONFIG, **(cfg or {})}
    expected = expected_dflash2_shapes(cfg)
    clean: dict[str, torch.Tensor] = {}
    dropped: list[str] = []

    for raw_k, tensor in raw_tensors.items():
        norm_k = normalize_tensor_key(raw_k)
        if norm_k is None:
            dropped.append(raw_k)
            continue
        if norm_k.endswith(".base_kernel") and norm_k in expected:
            exp_shape = expected[norm_k]
            if tuple(tensor.shape) != exp_shape and tuple(tensor.transpose(-1, -2).shape) == exp_shape:
                tensor = tensor.transpose(-1, -2).contiguous()
        clean[norm_k] = tensor.to(dtype=target_dtype).contiguous()

    missing = sorted(set(expected) - set(clean))
    unexpected = sorted(set(clean) - set(expected))
    if missing or unexpected:
        raise ValueError(
            f"Checkpoint key mismatch after sanitization!\n"
            f"  Dropped ({len(dropped)}): {dropped[:10]}\n"
            f"  Missing ({len(missing)}): {missing[:10]}\n"
            f"  Unexpected ({len(unexpected)}): {unexpected[:10]}"
        )

    shape_errors = [
        f"{k}: got {tuple(clean[k].shape)}, expected {exp_s}"
        for k, exp_s in expected.items()
        if tuple(clean[k].shape) != exp_s
    ]
    if shape_errors:
        raise ValueError("Tensor shape mismatch:\n  " + "\n  ".join(shape_errors))

    total_params = sum(t.numel() for t in clean.values())
    if strict_qwen4_check:
        if len(clean) != EXPECTED_TENSOR_COUNT:
            raise AssertionError(f"Expected {EXPECTED_TENSOR_COUNT} tensors, got {len(clean)}")
        if total_params != EXPECTED_PARAM_COUNT:
            raise AssertionError(f"Expected {EXPECTED_PARAM_COUNT:,} params, got {total_params:,}")
    return clean


def cmd_sanitize(args: argparse.Namespace) -> None:
    from safetensors.torch import load_file, save_file
    from deepspec.modeling.dflash2 import DFlash2DraftModel

    src = pathlib.Path(args.src_dir)
    dst = pathlib.Path(args.dst_dir)
    dst.mkdir(parents=True, exist_ok=True)

    st_single = src / "model.safetensors"
    st_index = src / "model.safetensors.index.json"
    pt_bin = src / "pytorch_model.bin"

    raw_tensors: dict[str, torch.Tensor] = {}
    if st_single.exists():
        raw_tensors = load_file(str(st_single), device="cpu")
    elif st_index.exists():
        idx_data = json.loads(st_index.read_text())
        for shard in sorted(set(idx_data["weight_map"].values())):
            raw_tensors.update(load_file(str(src / shard), device="cpu"))
    elif pt_bin.exists():
        raw_tensors = torch.load(str(pt_bin), map_location="cpu", weights_only=True)
    else:
        raise FileNotFoundError(f"No model.safetensors or pytorch_model.bin found in {src}")

    src_cfg = json.loads((src / "config.json").read_text()) if (src / "config.json").exists() else {}
    for stale_key in ("speculators_config", "verifier_config", "draft_vocab_mapping", "_attn_implementation"):
        src_cfg.pop(stale_key, None)

    merged_cfg = {**src_cfg, **CANONICAL_QWEN4_DFLASH2_CONFIG}
    if args.target_layer_ids:
        merged_cfg["target_layer_ids"] = args.target_layer_ids

    clean = sanitize_state_dict(
        raw_tensors,
        cfg=merged_cfg,
        target_dtype=torch.bfloat16,
        strict_qwen4_check=not args.allow_custom_dims,
    )
    save_file(clean, str(dst / "model.safetensors"), metadata={"format": "pt", "producer": "deepspec_dflash2"})
    (dst / "config.json").write_text(json.dumps(merged_cfg, indent=2) + "\n")
    print(
        f"[OK] Sanitized checkpoint written to {dst} "
        f"({len(clean)} tensors, {sum(t.numel() for t in clean.values()):,} BF16 params)."
    )

    if args.verify_reload:
        reloaded = DFlash2DraftModel.from_pretrained(str(dst), dtype=torch.bfloat16, attn_implementation="sdpa")
        print(f"[OK] Round-trip load into deepspec.modeling.dflash2.{type(reloaded).__name__} succeeded.")


def cmd_verify_taps(args: argparse.Namespace) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.hf_model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.hf_model, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    ).eval()

    inputs = tokenizer(args.prompt, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        out = model(**inputs, output_hidden_states=True, use_cache=False)

    hf_zero = [out.hidden_states[idx + 1].detach().cpu().float() for idx in args.layer_ids]
    hf_prev = [out.hidden_states[idx].detach().cpu().float() for idx in args.layer_ids]

    if not args.vllm_sample_pt:
        for idx, h in zip(args.layer_ids, hf_zero):
            print(f"  0-indexed post-layer {idx:2d} (hidden_states[{idx + 1:2d}]): shape={tuple(h.shape)}")
        return

    blob = torch.load(args.vllm_sample_pt, map_location="cpu", weights_only=False)
    vllm_states = blob.get("hidden_states", blob.get("aux_hidden_states")) if isinstance(blob, dict) else blob
    h_dim = hf_zero[0].shape[-1]
    if isinstance(vllm_states, torch.Tensor) and vllm_states.dim() == 3:
        v_list = (
            list(vllm_states.float().split(h_dim, dim=-1))
            if vllm_states.shape[-1] == len(args.layer_ids) * h_dim
            else [vllm_states[i].float() for i in range(len(args.layer_ids))]
        )
    else:
        v_list = [t.float() for t in vllm_states[: len(args.layer_ids)]]

    cos_exact, cos_shift = [], []
    for i, idx in enumerate(args.layer_ids):
        v = v_list[i].reshape(-1, h_dim)
        r0 = hf_zero[i].reshape(-1, h_dim)[: v.shape[0]]
        rp = hf_prev[i].reshape(-1, h_dim)[: v.shape[0]]
        vs = v[: r0.shape[0]]
        c0 = F.cosine_similarity(vs, r0, dim=-1).mean().item()
        cp = F.cosine_similarity(vs, rp, dim=-1).mean().item()
        cos_exact.append(c0)
        cos_shift.append(cp)
        print(f"  Tap {idx:2d}: cos_vs_post[{idx}]={c0:.6f} | cos_vs_post[{idx - 1}]={cp:.6f}")

    m0 = sum(cos_exact) / len(cos_exact)
    mp = sum(cos_shift) / len(cos_shift)
    rec = " ".join(str(x if m0 >= mp else x + 1) for x in args.layer_ids)
    pathlib.Path(args.write_env).write_text(f'VERIFIED_VLLM_TARGET_LAYER_IDS="{rec}"\n')
    print(f"[OK] Recommended tap IDs `{rec}` saved to {args.write_env}")


def cmd_self_test(_: argparse.Namespace) -> None:
    import tempfile
    from safetensors.torch import save_file
    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
    from deepspec.modeling.dflash2 import Qwen3DFlash2Model, compute_dflash2_loss

    print("[TEST 1/3] Verifying DeepSpec Qwen3DFlash2Model 81-tensor / 395,158,784-param serving export...")
    qcfg = Qwen3Config(**{**CANONICAL_QWEN4_DFLASH2_CONFIG, "_attn_implementation": "eager"})
    with torch.device("meta"):
        full_model = Qwen3DFlash2Model(qcfg)
    clean_meta = sanitize_state_dict(full_model.state_dict(), strict_qwen4_check=True)
    assert len(clean_meta) == EXPECTED_TENSOR_COUNT
    assert sum(t.numel() for t in clean_meta.values()) == EXPECTED_PARAM_COUNT

    print("[TEST 2/3] Verifying packed multi-anchor forward + DeepSpec CE+L1+Top16 selector backward...")
    mini_dict = {
        **CANONICAL_QWEN4_DFLASH2_CONFIG,
        "_attn_implementation": "eager",
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "vocab_size": 512,
        "draft_vocab_size": 512,
        "mask_token_id": 10,
        "num_anchors": 6,
        "selector_rank": 32,
    }
    mini_model = Qwen3DFlash2Model(Qwen3Config(**mini_dict)).to(torch.bfloat16)
    inp = torch.randint(0, 500, (2, 40))
    lmask = torch.zeros((2, 40), dtype=torch.uint8)
    lmask[:, 12:38] = 1
    th = torch.randn(2, 40, 5 * 128, dtype=torch.bfloat16) * 0.02
    tl = torch.randn(2, 40, 128, dtype=torch.bfloat16) * 0.02

    fwd_out = mini_model(input_ids=inp, target_hidden_states=th, loss_mask=lmask, target_last_hidden_states=tl)
    loss = compute_dflash2_loss(
        outputs=fwd_out,
        loss_decay_gamma=4.0,
        ce_loss_alpha=1.0,
        l1_loss_alpha=0.15,
        selector_loss_alpha=1.0,
        selector_miss_policy="strict",
    )
    loss.backward()
    assert not mini_model.embed_tokens.weight.requires_grad
    assert not mini_model.lm_head.weight.requires_grad
    assert mini_model.fc.weight.grad is not None and torch.isfinite(mini_model.fc.weight.grad).all()

    print("[TEST 3/3] Verifying 81-tensor safetensors round-trip reload into DeepSpec Qwen3DFlash2Model...")
    clean_mini = sanitize_state_dict(mini_model.state_dict(), cfg=mini_dict, strict_qwen4_check=False)
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td)
        save_file(clean_mini, str(p / "model.safetensors"))
        (p / "config.json").write_text(json.dumps(mini_dict, indent=2))
        reloaded = Qwen3DFlash2Model.from_pretrained(str(p), dtype=torch.bfloat16, attn_implementation="eager")
        assert isinstance(reloaded, Qwen3DFlash2Model)

    print("[PASS] DeepSpec native DFlash2 modeling, compound loss, and 81-tensor export passed all checks!")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    p_san = sub.add_parser("sanitize")
    p_san.add_argument("--src-dir", required=True)
    p_san.add_argument("--dst-dir", required=True)
    p_san.add_argument("--target-layer-ids", type=int, nargs="+", default=None)
    p_san.add_argument("--allow-custom-dims", action="store_true")
    p_san.add_argument("--verify-reload", action="store_true")
    p_san.set_defaults(func=cmd_sanitize)

    p_tap = sub.add_parser("verify-taps")
    p_tap.add_argument("--hf-model", default="Qwen/Qwen4-35B-A3B")
    p_tap.add_argument("--layer-ids", type=int, nargs="+", default=CANONICAL_QWEN4_TARGET_LAYERS)
    p_tap.add_argument("--prompt", default="Solve step by step: Find all positive divisors of 196.")
    p_tap.add_argument("--vllm-sample-pt", default=None)
    p_tap.add_argument("--write-env", default=".verified_tap_ids.env")
    p_tap.set_defaults(func=cmd_verify_taps)

    p_st = sub.add_parser("self-test")
    p_st.set_defaults(func=cmd_self_test)
    return p


if __name__ == "__main__":
    cli = build_parser().parse_args()
    cli.func(cli)
