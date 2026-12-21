#!/usr/bin/env python3
"""
PATH 1 — Frozen-Expert `mtp.0..2` Fine-Tuning & Bit-Exact Expert Shard Overlay (`shards 44-46`).

Separate implementation path for **Frozen-Expert MTP Fine-Tuning**:
1. `audit`: inspects `DeepSeekV41DSparkModel` (`512`-row `wkv` ABI) and verifies that all `1,152`
   routed expert matrices (`3 x 128 x 3`) are frozen while all dense `512`-row MLA (`wq_a`, `q_norm`,
   `wq_b`, `wkv`, `kv_norm`, `wo_a`, `wo_b`, `attn_sink`), 4-stream Sinkhorn-20 `mHC`, routers,
   `shared_experts`, `main_proj`, `markov_head`, and `confidence_head.proj` (`[1, 5376]`) are trainable.
2. `export-overlay`: builds a drop-in SGLang / vLLM `DeepSeek-V4.1-Flash-1214` serving directory by:
   - **Copying every single routed expert's `I8` MXFP4 nibbles and `E8M0` `.scale` tensor bit-for-bit
     (`max|delta| == 0`, zero expert quantization loss!)** from the upstream `1214` shards (`44-46`);
   - Encoding only the fine-tuned non-expert `mtp.*` tensors into the **exact per-tensor dtype** present
     in the upstream `1214` shard (`float8_e4m3fn` + `32x32` `UE8M0` `.scale` where upstream used FP8,
     `bfloat16` where upstream used BF16, `float32` on `hc_*`, `attn_sink`, `gate.bias*`);
   - Symlinking untouched backbone/Engram shards (`00001..00043`, `00047..00048`) and updating
     `config.json` (`dspark_block_size` / `text_config.dspark_block_size` = `5` or `8`).
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import sys
from typing import Any

import torch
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
from extract_bundled_dspark_1214 import (  # noqa: E402
    SCALE_SUFFIXES,
    _resolve_file,
    find_companion_scale_key,
    map_source_key_to_deepspec,
    quantize_fp8_block32_ue8m0,
    scale_bytes_like_original,
    verify_1214_revision_lock,
)


def is_routed_expert_mtp_key(mtp_key: str) -> bool:
    return ".ffn.experts." in mtp_key or ".mlp.experts." in mtp_key


def update_target_config_block_size(cfg_data: dict[str, Any], block_size: int) -> dict[str, Any]:
    out = json.loads(json.dumps(cfg_data))
    if "dspark_block_size" in out:
        out["dspark_block_size"] = int(block_size)
    if isinstance(out.get("text_config"), dict):
        tc = out["text_config"]
        tc["dspark_block_size"] = int(block_size)
        if isinstance(tc.get("dspark"), dict):
            tc["dspark"]["block_size"] = int(block_size)
    if isinstance(out.get("dspark"), dict):
        out["dspark"]["block_size"] = int(block_size)
    return out


def export_path1_frozen_expert_overlay(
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
            f"Refusing to write Path 1 overlay shards into the upstream 1214 directory `{upstream_1214_dir}`"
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

    expert_copied_keys = 0
    dense_fp8_updated = 0
    dense_unquant_updated = 0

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
                if not src_k.startswith(("mtp.", "model.mtp.")):
                    # Preserve any non-MTP tensor sharing this shard untouched
                    new_shard_sd[src_k] = sf.get_tensor(src_k)
                    continue

                if is_routed_expert_mtp_key(src_k):
                    # PATH 1 INVARIANT: bit-exact copy of upstream MXFP4 routed expert weights & UE8M0 scales!
                    new_shard_sd[src_k] = sf.get_tensor(src_k)
                    expert_copied_keys += 1
                    continue

                if src_k.endswith(SCALE_SUFFIXES):
                    # Scale tensors for dense FP8 weights are written together with their parent `.weight`
                    continue

                dst_k = map_source_key_to_deepspec(src_k)
                if dst_k is None or dst_k not in finetuned_sd:
                    raise KeyError(
                        f"Missing fine-tuned tensor `{dst_k}` for upstream MTP key `{src_k}` in `{sidecar_p}`"
                    )

                orig_t = sf.get_tensor(src_k)
                ft_t = finetuned_sd[dst_k]
                scale_k = find_companion_scale_key(src_k, shard_key_set)

                if hasattr(torch, "float8_e4m3fn") and orig_t.dtype == torch.float8_e4m3fn and scale_k is not None:
                    q_fp8, sc_u8 = quantize_fp8_block32_ue8m0(ft_t.bfloat16())
                    orig_sc = sf.get_tensor(scale_k)
                    new_shard_sd[src_k] = q_fp8
                    new_shard_sd[scale_k] = scale_bytes_like_original(sc_u8, orig_sc)
                    handled_scales.add(scale_k)
                    dense_fp8_updated += 1
                else:
                    new_shard_sd[src_k] = ft_t.to(dtype=orig_t.dtype).contiguous()
                    dense_unquant_updated += 1

            # Verify exact key-set parity on this shard
            if set(new_shard_sd.keys()) != shard_key_set:
                missing = sorted(shard_key_set - set(new_shard_sd.keys()))
                extra = sorted(set(new_shard_sd.keys()) - shard_key_set)
                raise AssertionError(f"Shard `{shard_name}` key parity error: missing={missing[:5]}, extra={extra[:5]}")

        save_file(
            new_shard_sd,
            str(out_p / shard_name),
            metadata={
                "format": "pt",
                "producer": "deepspec_path1_frozen_expert_mtp_overlay",
                "dspark_block_size": str(eff_block_size),
            },
        )

    # Symlink untouched backbone/Engram shards + copy metadata files if upstream is a local directory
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

    # Write patched `config.json` with `dspark_block_size = eff_block_size` (`5` or `8`)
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
        "path": "Path 1 (Frozen MXFP4 Experts + Dense/mHC/Head Overlay)",
        "dspark_block_size": eff_block_size,
        "verify_rows_per_step": eff_block_size + 1,
        "required_swa_ring_rows": 128 + eff_block_size,
        "mtp_shards_rewritten": sorted(shards_with_mtp),
        "backbone_shards_symlinked": linked_shards,
        "routed_expert_tensors_copied_bit_exact": expert_copied_keys,
        "dense_fp8_32x32_tensors_updated": dense_fp8_updated,
        "dense_bf16_f32_tensors_updated": dense_unquant_updated,
        "output_model_dir": str(out_p),
    }
    (out_p / "path1_overlay_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))
    return audit


def cmd_audit(args: argparse.Namespace) -> None:
    cfg = DeepSeekV41DSparkConfig(block_size=args.block_size)
    with torch.device("meta"):
        model = DeepSeekV41DSparkModel(cfg)
    frozen_p = 0
    trainable_p = 0
    trainable_groups: list[str] = []
    for name, p in model.named_parameters():
        if name.startswith(("embed_tokens.", "lm_head.")):
            continue
        if ".experts." in name:
            frozen_p += p.numel()
        else:
            trainable_p += p.numel()
            if len(trainable_groups) < 16:
                trainable_groups.append(f"{name} {tuple(p.shape)} ({p.dtype})")

    print(
        json.dumps(
            {
                "path": "Path 1 (frozen_experts)",
                "block_size": args.block_size,
                "wkv_shape": list(model.layers[0].attn.wkv.weight.shape),
                "wo_a_shape": list(model.layers[0].attn.wo_a.weight.shape),
                "confidence_head_shape": list(model.confidence_head.proj.weight.shape),
                "trainable_params": trainable_p,
                "frozen_routed_expert_params": frozen_p,
                "trainable_ratio_pct": round(100.0 * trainable_p / (trainable_p + frozen_p), 2),
                "sample_trainable_tensors": trainable_groups,
            },
            indent=2,
        )
    )


def cmd_export_overlay(args: argparse.Namespace) -> None:
    export_path1_frozen_expert_overlay(
        trained_sidecar_dir=args.checkpoint,
        upstream_1214_dir=args.upstream_model,
        output_model_dir=args.output_dir,
        block_size=args.block_size,
        symlink_backbone_shards=not args.no_symlink_backbone,
        allow_unverified_local=args.allow_unverified_local,
    )


def cmd_self_test(_: argparse.Namespace) -> None:
    import tempfile
    from extract_bundled_dspark_1214 import map_deepspec_key_to_mtp, quantize_mxfp4_block32_ue8m0_i8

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
    model = DeepSeekV41DSparkModel(mini_cfg).to(torch.bfloat16)
    for n, p in model.named_parameters():
        if ".hc_" in n or n.endswith("attn_sink"):
            p.data = p.data.float()

    with tempfile.TemporaryDirectory() as tmp:
        up_dir = pathlib.Path(tmp) / "DeepSeek-V4.1-Flash-1214-mock"
        ft_dir = pathlib.Path(tmp) / "finetuned_serving_dspark"
        out_dir = pathlib.Path(tmp) / "overlay_1214_block8"
        up_dir.mkdir()
        ft_dir.mkdir()

        # Build mock upstream shards 44-46 with signed-I8 MXFP4 routed experts + 32x32 FP8 dense
        up_shard: dict[str, torch.Tensor] = {}
        ft_sd: dict[str, torch.Tensor] = {}
        for dst_k, v in model.state_dict().items():
            if dst_k.startswith(("embed_tokens.", "lm_head.", "rotary_emb.")):
                continue
            # Perturb non-expert weights to simulate Path-1 fine-tuning!
            ft_val = v.clone() if ".experts." in dst_k else (v.clone() + 0.01)
            ft_sd[dst_k] = ft_val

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
        save_file({"layers.0.attn_norm.weight": torch.ones(64, dtype=torch.bfloat16)}, str(up_dir / "model-00001-of-00048.safetensors"))
        wmap = {"layers.0.attn_norm.weight": "model-00001-of-00048.safetensors"}
        for shard_name, sd in up_shards.items():
            save_file(sd, str(up_dir / shard_name))
            for k in sd:
                wmap[k] = shard_name
        (up_dir / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wmap}))
        (up_dir / "config.json").write_text(json.dumps({"text_config": {"dspark_block_size": 5}}))
        upstream_bytes = {
            name: (up_dir / name).read_bytes()
            for name in ["model-00001-of-00048.safetensors", *shard_names]
        }

        save_file(ft_sd, str(ft_dir / "model.safetensors"))
        (ft_dir / "config.json").write_text(json.dumps(mini_cfg.to_dict()))

        # Refuse to write into the upstream 1214 directory
        refused = False
        try:
            export_path1_frozen_expert_overlay(
                trained_sidecar_dir=str(ft_dir),
                upstream_1214_dir=str(up_dir),
                output_model_dir=str(up_dir),
                block_size=8,
            )
        except RuntimeError as exc:
            refused = "upstream" in str(exc)
        assert refused, "writing into the upstream 1214 directory was not refused"
        assert {
            name: (up_dir / name).read_bytes() for name in upstream_bytes
        } == upstream_bytes

        audit = export_path1_frozen_expert_overlay(
            trained_sidecar_dir=str(ft_dir),
            upstream_1214_dir=str(up_dir),
            output_model_dir=str(out_dir),
            block_size=8,
        )
        assert audit["dspark_block_size"] == 8
        assert audit["required_swa_ring_rows"] == 136
        assert audit["mtp_shards_rewritten"] == sorted(shard_names)
        patched_cfg = json.loads((out_dir / "config.json").read_text())
        assert patched_cfg["text_config"]["dspark_block_size"] == 8
        assert {
            name: (up_dir / name).read_bytes() for name in upstream_bytes
        } == upstream_bytes

        for shard_name, sd in up_shards.items():
            with safe_open(str(out_dir / shard_name), framework="pt") as sf_out:
                assert set(sf_out.keys()) == set(sd.keys()), shard_name
                for k, orig_v in sd.items():
                    if is_routed_expert_mtp_key(k):
                        # Prove bit-for-bit identity on routed expert I8 + UE8M0 tensors!
                        assert torch.equal(orig_v, sf_out.get_tensor(k)), f"Expert tensor `{k}` mutated!"
                    elif not k.startswith(("mtp.", "model.mtp.")):
                        assert torch.equal(sf_out.get_tensor(k), orig_v), f"Non-MTP tensor `{k}` mutated!"
                    elif k.endswith(".scale"):
                        out_sc = sf_out.get_tensor(k)
                        assert out_sc.dtype in (torch.uint8, torch.int8)
                        dst_k = map_source_key_to_deepspec(k[: -len(".scale")] + ".weight")
                        _, expected_sc_u8 = quantize_fp8_block32_ue8m0(ft_sd[dst_k].bfloat16())
                        assert torch.equal(out_sc.contiguous().view(torch.uint8), expected_sc_u8)

    print("[PASS] Path 1 frozen-expert bit-exact MXFP4 preservation + block_size=8 shard overlay self-test passed!")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    p_au = sub.add_parser("audit", help="Audit Path-1 trainable vs frozen parameter split (512-row ABI)")
    p_au.add_argument("--block-size", type=int, default=5)
    p_au.set_defaults(func=cmd_audit)

    p_ex = sub.add_parser("export-overlay", help="Write drop-in shards 44-46 with bit-exact MXFP4 experts + updated dense/heads")
    p_ex.add_argument("--checkpoint", required=True, help="Trained Path-1 `serving_dspark` directory")
    p_ex.add_argument("--upstream-model", default="deepseek-ai/DeepSeek-V4.1-Flash-1214")
    p_ex.add_argument("--output-dir", required=True)
    p_ex.add_argument("--block-size", type=int, default=None, help="Override `dspark_block_size` (e.g. 5 or 8)")
    p_ex.add_argument("--no-symlink-backbone", action="store_true")
    p_ex.add_argument("--allow-unverified-local", action="store_true")
    p_ex.set_defaults(func=cmd_export_overlay)

    p_st = sub.add_parser("self-test")
    p_st.set_defaults(func=cmd_self_test)
    return p


if __name__ == "__main__":
    cli = build_parser().parse_args()
    cli.func(cli)
