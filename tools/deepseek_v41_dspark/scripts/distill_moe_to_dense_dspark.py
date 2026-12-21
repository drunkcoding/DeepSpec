#!/usr/bin/env python3
"""
Standalone MoE-128 -> Dense-MLA-13824 SwiGLU & VanillaMarkov -> RNNHead Distiller for DeepSeek-V4.1-Flash-1214.

Converts the extracted `14.06B`-param bundled `1214` 3-stage MoE-128 Top-3 DSpark (`mtp.0..2`, `512`-row KV ABI)
sidecar into a warm-started `~1.05B`-param (`~590 MiB` NVFP4) `Dense-MLA-RNN` sidecar:
1. Exact copy of `main_proj`, `main_norm`, `norm`, all 3 `512`-row in-place-RoPE `MLA-SWA-128` blocks,
   4-stream Sinkhorn-20 `hc_{attn,ffn}` modules (FP32), `DeepSeekRMSNorm` layers, and `confidence_head`.
2. Stage-wise MoE-128 -> `13824`-wide SwiGLU FFN distillation:
   - Channels `[0 : 2304]`: lossless copy of `shared_experts` (`100%` activation weight).
   - Channels `[2304 : 13824]` (`11,520` channels): router-weighted Hamilton rank allocation across
     all active routed experts + gate-collinear rank-1 QR/SVD bilinear neuron fusion (`svd_hybrid`),
     followed by closed-form Dual Woodbury Eigensolver multi-lambda held-out cross-validated `w2` (`down_proj`) refit.
   - Optional `--target-cache`: propagates real `[36, 37, 38]` 4-stream mHC `TargetCache` hidden states
     through `main_proj -> main_norm` and each stage's `MLA-SWA-128` block so stage `l` is calibrated on its
     true in-distribution post-`ffn_norm` activations.
3. Step-0 equivalent `VanillaMarkov` -> `RNNHead` initialization (`markov_w1`, `markov_w2`, and optimal
   `tanh`-gain `joint_proj`).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

import torch
from safetensors.torch import save_file

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deepspec.modeling.dspark.deepseek_v41 import (  # noqa: E402
    DeepSeekV41DSparkConfig,
    DeepSeekV41DSparkModel,
)
from deepspec.modeling.dspark.deepseek_v41.distill_init import (  # noqa: E402
    _load_sidecar_tensors,
    distill_moe_layer_to_dense_swiglu,
    distill_moe_sidecar_into_dense_model,
)
from deepspec.modeling.dspark.markov_head import VanillaMarkov  # noqa: E402

FP32_EXACT_KEY_RE_STR = ("hc_attn.", "hc_ffn.", "attn_sink", "gate.bias")


@torch.no_grad()
def collect_empirical_layer_activations_from_cache(
    *,
    moe_sidecar_path: str,
    target_cache_dir: str,
    target_model: str,
    max_tokens: int = 8192,
    device: torch.device | str = "cpu",
) -> dict[int, torch.Tensor]:
    """
    Propagate real `[36, 37, 38]` `TargetCache` samples through the true `1214` MoE DSpark stages
    to capture exact in-distribution post-`ffn_norm` FFN inputs `X_l` (`[M, 5120]`) for stages `l = 0, 1, 2`.
    """
    from deepspec.data import CacheDataset
    from deepspec.trainer.dflash2_trainer import load_target_embed_and_head_fast

    dev = torch.device(device)
    src_cfg_p = pathlib.Path(moe_sidecar_path) / "config.json"
    src_dict = json.loads(src_cfg_p.read_text(encoding="utf-8")) if src_cfg_p.exists() else {}
    src_dict.pop("model_type", None)
    moe_cfg = DeepSeekV41DSparkConfig(**{**src_dict, "ffn_type": "moe"})
    moe_cfg._attn_implementation = "sdpa"

    teacher = DeepSeekV41DSparkModel.from_pretrained(
        moe_sidecar_path,
        config=moe_cfg,
        dtype=torch.bfloat16,
    ).to(dev).eval()
    emb_w, head_w = load_target_embed_and_head_fast(target_model, torch.bfloat16)
    teacher.initialize_embeddings_and_head(embed_tokens=emb_w.to(dev), lm_head=head_w.to(dev), freeze=True)
    del emb_w, head_w

    ds = CacheDataset(cache_dir=target_cache_dir)
    collected: dict[int, list[torch.Tensor]] = {i: [] for i in range(moe_cfg.num_hidden_layers)}
    hooks = []

    for l_idx, layer in enumerate(teacher.layers):
        def _make_hook(idx: int):
            def _h(_mod, _inp, out):
                flat = out.detach().reshape(-1, out.size(-1)).float().cpu()
                collected[idx].append(flat)
            return _h

        hooks.append(layer.ffn_norm.register_forward_hook(_make_hook(l_idx)))

    seen_tokens = 0
    try:
        for s_idx in range(len(ds)):
            if seen_tokens >= max_tokens:
                break
            item = ds[s_idx]
            inp = item["input_ids"].unsqueeze(0).to(device=dev, dtype=torch.long)
            lmask = item["loss_mask"].unsqueeze(0).to(device=dev)
            th = item["target_hidden_states"].unsqueeze(0).to(device=dev, dtype=torch.bfloat16)
            if inp.size(1) < 24 or int(lmask.sum().item()) < 8:
                continue
            teacher(input_ids=inp, target_hidden_states=th, loss_mask=lmask)
            seen_tokens += int(teacher.num_anchors * teacher.block_size)
    finally:
        for h in hooks:
            h.remove()
        del teacher

    return {
        idx: torch.cat(chunks, dim=0)[:max_tokens]
        for idx, chunks in collected.items()
        if chunks
    }


def export_distilled_dense_sidecar(
    *,
    moe_sidecar_path: str,
    output_dir: str,
    intermediate_size: int = 13824,
    markov_head_type: str = "rnn",
    method: str = "svd_hybrid",
    target_cache_dir: str | None = None,
    target_model: str = "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    num_calib_samples: int = 4096,
    num_val_samples: int = 1024,
    ridge_lambda_rel: float = 0.05,
    collinear_cosine: float = 0.85,
    seed: int = 42,
) -> dict[str, Any]:
    src_cfg_p = pathlib.Path(moe_sidecar_path) / "config.json"
    src_dict = json.loads(src_cfg_p.read_text(encoding="utf-8")) if src_cfg_p.exists() else {}
    for drop_k in ("model_type", "architectures", "quantization_config", "extracted_tensor_count"):
        src_dict.pop(drop_k, None)

    dense_cfg = DeepSeekV41DSparkConfig(
        **{
            **src_dict,
            "ffn_type": "dense",
            "intermediate_size": int(intermediate_size),
            "markov_head_type": str(markov_head_type),
        }
    )
    dense_cfg._attn_implementation = "sdpa"
    work_dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    calib_per_layer = None
    if target_cache_dir:
        print(f"[distill] Collecting empirical post-MLA activations from TargetCache `{target_cache_dir}`...")
        calib_per_layer = collect_empirical_layer_activations_from_cache(
            moe_sidecar_path=moe_sidecar_path,
            target_cache_dir=target_cache_dir,
            target_model=target_model,
            max_tokens=int(num_calib_samples + num_val_samples),
            device=work_dev,
        )

    dense_model = DeepSeekV41DSparkModel(dense_cfg).to(dtype=torch.bfloat16)
    report = distill_moe_sidecar_into_dense_model(
        dense_model=dense_model,
        moe_sidecar_path=moe_sidecar_path,
        method=method,
        calib_hidden_per_layer=calib_per_layer,
        num_calib_samples=num_calib_samples,
        num_val_samples=num_val_samples,
        ridge_lambda_rel=ridge_lambda_rel,
        collinear_cosine=collinear_cosine,
        device=work_dev,
        seed=seed,
    )

    clean_sd: dict[str, torch.Tensor] = {}
    for k, v in dense_model.state_dict().items():
        if k.startswith(("embed_tokens.", "lm_head.", "rotary_emb.")):
            continue
        keep_fp32 = any(tok in k for tok in FP32_EXACT_KEY_RE_STR)
        out_dtype = torch.float32 if keep_fp32 else torch.bfloat16
        clean_sd[k] = v.detach().to(device="cpu", dtype=out_dtype).contiguous()

    out_p = pathlib.Path(output_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    save_file(
        clean_sd,
        str(out_p / "model.safetensors"),
        metadata={
            "format": "pt",
            "producer": "deepspec_distill_moe_to_dense_dspark",
            "distill_method": method,
            "target_revision_lock": "deepseek-v4.1-flash-1214",
        },
    )

    cfg_dict = dense_cfg.to_dict()
    cfg_dict.update(
        {
            "architectures": ["DeepSeekV41DSparkModel"],
            "model_type": "deepseek_v41_dspark",
            "has_embed_tokens": False,
            "tie_word_embeddings": False,
            "torch_dtype": "bfloat16",
            "target_revision_lock": "deepseek-v4.1-flash-1214",
            "warmstart_distilled_from": str(moe_sidecar_path),
            "warmstart_distill_method": method,
        }
    )
    cfg_dict.pop("_attn_implementation", None)
    (out_p / "config.json").write_text(json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8")

    report["output_dir"] = str(out_p)
    report["exported_tensors"] = len(clean_sd)
    report["total_params"] = sum(int(t.numel()) for t in clean_sd.values())
    report["total_gib_bf16"] = round(sum(t.numel() * t.element_size() for t in clean_sd.values()) / (1024**3), 3)
    (out_p / "distillation_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def cmd_distill(args: argparse.Namespace) -> None:
    export_distilled_dense_sidecar(
        moe_sidecar_path=args.moe_sidecar,
        output_dir=args.output_dir,
        intermediate_size=args.intermediate_size,
        markov_head_type=args.markov_head_type,
        method=args.method,
        target_cache_dir=args.target_cache,
        target_model=args.target_model,
        num_calib_samples=args.calib_samples,
        num_val_samples=args.val_samples,
        ridge_lambda_rel=args.ridge_lambda,
        collinear_cosine=args.collinear_cosine,
        seed=args.seed,
    )


def cmd_compare_methods(args: argparse.Namespace) -> None:
    moe_sd = _load_sidecar_tensors(args.moe_sidecar)
    src_cfg_p = pathlib.Path(args.moe_sidecar) / "config.json"
    src_cfg = json.loads(src_cfg_p.read_text(encoding="utf-8")) if src_cfg_p.exists() else {}
    h_size = int(src_cfg.get("hidden_size", 5120))
    n_routed = int(src_cfg.get("num_routed_experts", 128))
    top_k = int(src_cfg.get("num_experts_per_tok", 3))
    r_scale = float(src_cfg.get("routed_scaling_factor", 1.5))
    s_func = str(src_cfg.get("router_scoring_func", "sqrtsoftplus"))
    sw_lim = float(src_cfg.get("swiglu_limit", 10.0))
    work_dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    from deepspec.modeling.dspark.deepseek_v41.modeling import DeepSeekSwiGLUMLP

    results = {}
    for m in ("topk_experts", "global_leverage", "svd_hybrid"):
        mlp = DeepSeekSwiGLUMLP(h_size, int(args.intermediate_size), swiglu_limit=sw_lim).to(torch.bfloat16)
        ln_w = moe_sd.get(
            "layers.0.ffn_norm.weight",
            moe_sd.get("layers.0.post_attention_layernorm.weight", torch.ones(h_size)),
        )
        rep = distill_moe_layer_to_dense_swiglu(
            layer_idx=0,
            moe_sd=moe_sd,
            dense_mlp=mlp,
            post_attn_ln_weight=ln_w,
            num_routed_experts=n_routed,
            top_k=top_k,
            routed_scaling_factor=r_scale,
            router_scoring_func=s_func,
            swiglu_limit=sw_lim,
            method=m,
            num_calib_samples=args.calib_samples,
            num_val_samples=args.val_samples,
            ridge_lambda_rel=args.ridge_lambda,
            device=work_dev,
        )
        results[m] = rep
    print(json.dumps(results, indent=2))


def cmd_self_test(_: argparse.Namespace) -> None:
    import tempfile

    torch.manual_seed(1214)
    # 1. Build a mini 16-expert Top-3 + 1 shared MoE DSpark teacher (`512`-row style in-place RoPE) with VanillaMarkov
    moe_cfg = DeepSeekV41DSparkConfig(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=3,
        num_target_layers=40,
        target_layer_ids=[36, 37, 38],
        num_attention_heads=8,
        kv_latent_dim=32,
        qk_rope_head_dim=16,
        q_lora_rank=32,
        o_lora_rank_per_group=8,
        o_num_groups=4,
        sliding_window=32,
        ffn_type="moe",
        moe_intermediate_size=16,
        num_routed_experts=16,
        num_experts_per_tok=3,
        num_shared_experts=1,
        block_size=5,
        mask_token_id=250,
        num_anchors=4,
        markov_rank=16,
        markov_head_type="vanilla",
    )
    moe_cfg._attn_implementation = "sdpa"
    teacher = DeepSeekV41DSparkModel(moe_cfg).to(torch.bfloat16).eval()

    with tempfile.TemporaryDirectory() as tmp:
        moe_dir = pathlib.Path(tmp) / "moe_1214"
        dense_dir = pathlib.Path(tmp) / "dense_1214_rnn"
        moe_dir.mkdir(parents=True)

        moe_sd = {
            k: v.detach().clone()
            for k, v in teacher.state_dict().items()
            if not k.startswith(("embed_tokens.", "lm_head.", "rotary_emb."))
        }
        save_file(moe_sd, str(moe_dir / "model.safetensors"))
        (moe_dir / "config.json").write_text(json.dumps(moe_cfg.to_dict(), indent=2))

        report = export_distilled_dense_sidecar(
            moe_sidecar_path=str(moe_dir),
            output_dir=str(dense_dir),
            intermediate_size=96,  # 6 * 16 = 96 (exact 6x ratio matching 13824 / 2304)
            markov_head_type="rnn",
            method="svd_hybrid",
            num_calib_samples=512,
            num_val_samples=256,
            ridge_lambda_rel=0.05,
        )

        # Verify held-out validation error strictly improved via Woodbury refit and cosine > 0.75
        for l_rep in report["layers"]:
            assert l_rep["val_rel_l2_after_refit"] <= l_rep["val_rel_l2_before_refit"]
            assert l_rep["val_cosine_after_refit"] > 0.75, f"Low distillation cosine: {l_rep}"

        # Verify step-0 RNNHead matches VanillaMarkov transition logits closely
        dense_cfg = DeepSeekV41DSparkConfig(**json.loads((dense_dir / "config.json").read_text()))
        dense_cfg._attn_implementation = "sdpa"
        student = DeepSeekV41DSparkModel.from_pretrained(str(dense_dir), config=dense_cfg, dtype=torch.bfloat16).eval()

        assert isinstance(teacher.markov_head, VanillaMarkov)
        toks = torch.randint(0, 200, (2, 3, 5))
        h_dummy = torch.randn(2, 3, 5, 64, dtype=torch.bfloat16)
        base_logits = torch.zeros(2, 3, 5, 256, dtype=torch.bfloat16)
        v_out = teacher.markov_head.apply_block_logits(base_logits, token_ids=toks, hidden_states=h_dummy)
        r_out = student.markov_head.apply_block_logits(base_logits, token_ids=toks, hidden_states=h_dummy)
        markov_cos = torch.nn.functional.cosine_similarity(v_out.float().flatten(), r_out.float().flatten(), dim=0).item()
        assert markov_cos > 0.995, f"Expected step-0 RNNHead ~ VanillaMarkov (>0.995 cosine), got {markov_cos:.5f}"

    print(
        f"[PASS] distill_moe_to_dense_dspark self-test passed! "
        f"(layer0 cosine={report['layers'][0]['val_cosine_after_refit']:.4f}, "
        f"RNNHead vs VanillaMarkov step-0 cosine={markov_cos:.5f})"
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    p_dt = sub.add_parser("distill", help="Distill 1214 MoE-128 sidecar into Dense-MLA-RNN sidecar")
    p_dt.add_argument(
        "--moe-sidecar",
        default="./artifacts/checkpoints/deepseek_v41_flash_1214_bundled_dspark",
    )
    p_dt.add_argument(
        "--output-dir",
        default="./artifacts/checkpoints/deepseek_v41_flash_1214_distilled_dense_mla_rnn",
    )
    p_dt.add_argument("--intermediate-size", type=int, default=13824)
    p_dt.add_argument("--markov-head-type", choices=["rnn", "gated", "vanilla"], default="rnn")
    p_dt.add_argument(
        "--method",
        choices=["svd_hybrid", "topk_experts", "global_leverage"],
        default="svd_hybrid",
    )
    p_dt.add_argument("--target-cache", default=None, help="Optional TargetCache shard for empirical post-MLA activations")
    p_dt.add_argument("--target-model", default="deepseek-ai/DeepSeek-V4.1-Flash-1214")
    p_dt.add_argument("--calib-samples", type=int, default=4096)
    p_dt.add_argument("--val-samples", type=int, default=1024)
    p_dt.add_argument("--ridge-lambda", type=float, default=0.05)
    p_dt.add_argument("--collinear-cosine", type=float, default=0.85)
    p_dt.add_argument("--seed", type=int, default=42)
    p_dt.set_defaults(func=cmd_distill)

    p_cm = sub.add_parser("compare-methods", help="Compare svd_hybrid vs topk_experts vs global_leverage")
    p_cm.add_argument("--moe-sidecar", required=True)
    p_cm.add_argument("--intermediate-size", type=int, default=13824)
    p_cm.add_argument("--calib-samples", type=int, default=4096)
    p_cm.add_argument("--val-samples", type=int, default=1024)
    p_cm.add_argument("--ridge-lambda", type=float, default=0.05)
    p_cm.set_defaults(func=cmd_compare_methods)

    p_st = sub.add_parser("self-test")
    p_st.set_defaults(func=cmd_self_test)
    return p


if __name__ == "__main__":
    cli = build_parser().parse_args()
    cli.func(cli)
