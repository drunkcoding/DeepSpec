#!/usr/bin/env python3
"""
Self-Contained BF16 -> FP8 & NVFP4 Quantization + Packing Auditor for DeepSpec DFlash2.

Imports strictly from `deepspec` (zero external `dflash` repo dependency).
Enforces the 35-linear whitelist (`235,929,600` params) / 46-tensor BF16 exclusion (`159,229,184` params)
contract and guards against `NVIDIA/Model-Optimizer#868` (`uint8` vs `float8_e4m3fn` unpacking) and
`sglang#39087` (silent ~0% quantized acceptance).
"""

from __future__ import annotations

import argparse
import copy
import json
import pathlib
import re
import sys
from types import SimpleNamespace
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from verify_taps_and_sanitize import (  # noqa: E402
    CANONICAL_QWEN4_DFLASH2_CONFIG,
    expected_dflash2_shapes,
)

WHITELIST_LINEAR_RE = re.compile(
    r"^layers\.[0-4]\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))$"
)

LLM_COMPRESSOR_BF16_IGNORE: list[str] = [
    "lm_head",
    "embed_tokens",
    "fc",
    "re:.*candidate_selector.*",
    "re:.*attention_conv.*",
    "re:.*mlp_conv.*",
    "re:.*norm.*",
    "re:.*confidence_head.*",
]


def partition_serving_dflash2_shapes(cfg: dict[str, Any]) -> dict[str, Any]:
    shapes = expected_dflash2_shapes(cfg)
    quant_keys: list[str] = []
    bf16_keys: list[str] = []
    quant_params = 0
    bf16_params = 0

    for k, s in shapes.items():
        n = 1
        for d in s:
            n *= d
        mod = k[: -len(".weight")] if k.endswith(".weight") else k
        if WHITELIST_LINEAR_RE.match(mod):
            quant_keys.append(mod)
            quant_params += n
        else:
            bf16_keys.append(k)
            bf16_params += n

    return {
        "quant_linears": sorted(quant_keys),
        "bf16_tensors_list": sorted(bf16_keys),
        "total_tensors": len(shapes),
        "quant_tensors": len(quant_keys),
        "bf16_tensors": len(bf16_keys),
        "total_params": quant_params + bf16_params,
        "quant_params": quant_params,
        "bf16_params": bf16_params,
    }


def strip_training_heads_for_export(model: nn.Module) -> None:
    """Remove training-only copied `embed_tokens` and `lm_head` before saving 81-tensor serving checkpoint."""
    for attr in ("embed_tokens", "lm_head"):
        if hasattr(model, attr):
            delattr(model, attr)


def restore_radixark_serving_contract(ckpt_dir: pathlib.Path) -> None:
    from safetensors.torch import load_file, save_file

    st_path = ckpt_dir / "model.safetensors"
    if st_path.exists():
        tensors = load_file(str(st_path), device="cpu")
        updated: dict[str, torch.Tensor] = {}
        changed = False
        for k, v in tensors.items():
            if k.startswith(("embed_tokens.", "lm_head.", "rotary_emb.")):
                changed = True
                continue
            if k in (
                "candidate_selector.predecessor_codebook.weight",
                "candidate_selector.successor_codebook.weight",
            ):
                k = k[: -len(".weight")]
                changed = True
            if "codebook" in k and v.dtype != torch.bfloat16:
                v = v.to(torch.bfloat16)
                changed = True
            updated[k] = v
        if changed:
            save_file(updated, str(st_path), metadata={"format": "pt"})

    cfg_path = ckpt_dir / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text())
        cfg.update(
            {
                "architectures": ["DFlash2DraftModel"],
                "vocab_size": 248320,
                "draft_vocab_size": 248320,
                "head_dim": 128,
                "has_embed_tokens": False,
                "tie_word_embeddings": False,
            }
        )
        cfg.pop("_attn_implementation", None)
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")


@torch.inference_mode()
def build_target_tap_calib_batches(
    target_model_path: str,
    calib_jsonl: str,
    layer_ids: list[int],
    block_size: int = 8,
    mask_token_id: int = 248077,
    num_samples: int = 512,
    seq_len: int = 2048,
) -> list[dict[str, torch.Tensor]]:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from deepspec.modeling.dspark.common import extract_context_feature

    tokenizer = AutoTokenizer.from_pretrained(target_model_path, trust_remote_code=True)
    target = AutoModelForCausalLM.from_pretrained(
        target_model_path,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    ).eval()
    embed_weight = target.get_input_embeddings().weight.detach()

    rows = [
        json.loads(line)
        for line in pathlib.Path(calib_jsonl).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ][:num_samples]

    batches: list[dict[str, torch.Tensor]] = []
    for row in rows:
        msgs = row.get("conversations") or row.get("messages") or []
        text = (
            tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            if msgs
            else row.get("text", "")
        )
        if not text:
            continue
        toks = tokenizer(text, return_tensors="pt", truncation=True, max_length=seq_len)["input_ids"].to(target.device)
        if toks.shape[1] < block_size * 2:
            continue
        out = target(toks, output_hidden_states=True, use_cache=False)
        ctx_len = toks.shape[1] - block_size
        th = extract_context_feature(out.hidden_states, layer_ids)[:, :ctx_len, :].detach().to("cpu", torch.bfloat16)

        blk_ids = torch.full((1, block_size), mask_token_id, dtype=torch.long, device=embed_weight.device)
        blk_ids[0, 0] = toks[0, ctx_len]
        ne = F.embedding(blk_ids, embed_weight).detach().to("cpu", torch.bfloat16)
        pos = torch.arange(0, ctx_len + block_size, dtype=torch.long).unsqueeze(0)
        batches.append({"target_hidden_states": th, "noise_embedding": ne, "position_ids": pos})

    del target
    torch.cuda.empty_cache()
    return batches


def cmd_audit_whitelist(_: argparse.Namespace) -> None:
    stats = partition_serving_dflash2_shapes(CANONICAL_QWEN4_DFLASH2_CONFIG)
    assert stats["quant_tensors"] == 35
    assert stats["bf16_tensors"] == 46
    assert stats["total_tensors"] == 81
    assert stats["total_params"] == 395_158_784

    bf16_mb = stats["total_params"] * 2 / 1e6
    fp8_mb = (stats["quant_params"] * 1.0 + stats["bf16_params"] * 2.0 + 35 * 6144 * 4) / 1e6
    nvfp4_mb = (stats["quant_params"] * (0.5 + 1.0 / 16.0) + stats["bf16_params"] * 2.0) / 1e6
    print("[PASS] DeepSpec DFlash2 35-Linear Whitelist Audit:")
    print(f"       Total serving tensors : {stats['total_tensors']} ({stats['total_params']:,} params)")
    print(f"       Quantized linears     : {stats['quant_tensors']} ({stats['quant_params']:,} params = 59.71%)")
    print(f"       Preserved in BF16     : {stats['bf16_tensors']} ({stats['bf16_params']:,} params = 40.29%)")
    print(f"       Projected Sizes       : BF16={bf16_mb:.1f} MB -> FP8={fp8_mb:.1f} MB -> NVFP4={nvfp4_mb:.1f} MB")


def cmd_fp8(args: argparse.Namespace) -> None:
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import QuantizationModifier
    from deepspec.modeling.dflash2 import DFlash2DraftModel

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    bf16_ref = DFlash2DraftModel.from_pretrained(
        args.checkpoint, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device).eval()
    model = copy.deepcopy(bf16_ref)
    strip_training_heads_for_export(model)

    non_whitelisted = [
        name
        for name, mod in model.named_modules()
        if isinstance(mod, (nn.Linear, nn.Embedding)) and not WHITELIST_LINEAR_RE.match(name)
    ]
    recipe = QuantizationModifier(
        targets="Linear",
        scheme="FP8_DYNAMIC",
        ignore=sorted(set([*LLM_COMPRESSOR_BF16_IGNORE, *non_whitelisted])),
    )
    oneshot(model=model, recipe=recipe)

    with torch.inference_mode():
        h = int(model.config.hidden_size)
        n_aux = len(model.target_layer_ids)
        ctx_len, blk = 64, int(model.block_size)
        th = torch.randn(1, ctx_len, n_aux * h, device=device, dtype=torch.bfloat16) * 0.02
        ne = torch.randn(1, blk, h, device=device, dtype=torch.bfloat16) * 0.02
        pos = torch.arange(ctx_len + blk, device=device).unsqueeze(0)
        out_ref = bf16_ref.forward_backbone(position_ids=pos, noise_embedding=ne, target_hidden_states=th).float()
        out_fp8 = model.forward_backbone(position_ids=pos, noise_embedding=ne, target_hidden_states=th).float()
        cos_sim = F.cosine_similarity(out_ref.reshape(-1, h), out_fp8.reshape(-1, h), dim=-1).mean().item()

    print(f"[FP8] Backbone cosine similarity vs BF16: {cos_sim:.6f} (gate >= {args.min_cosine})")
    if cos_sim < args.min_cosine:
        raise RuntimeError(f"FP8 cosine similarity {cos_sim:.6f} < {args.min_cosine}!")

    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir), safe_serialization=True)
    restore_radixark_serving_contract(out_dir)
    print(f"[OK] Saved FP8 DFlash2 drafter to {out_dir}")


def build_modelopt_cfg(mode: str) -> dict[str, Any]:
    import modelopt.torch.quantization as mtq

    cfg = copy.deepcopy(mtq.NVFP4_DEFAULT_CFG)
    q_cfg = cfg["quant_cfg"]
    if mode == "w4a16":
        q_cfg["*input_quantizer"] = {"enable": False}
    for pat in (
        "*candidate_selector*",
        "*predecessor_codebook*",
        "*successor_codebook*",
        "*hidden_projection*",
        "*attention_conv*",
        "*mlp_conv*",
        "fc*",
        "*fc.*",
        "*norm*",
        "*lm_head*",
        "*embed_tokens*",
        "*confidence_head*",
    ):
        q_cfg[pat] = {"enable": False}
    return cfg


def audit_modelopt_nvfp4_packing(export_dir: pathlib.Path) -> None:
    from safetensors.torch import load_file

    fp8_unpacked: list[str] = []
    uint8_packed: list[str] = []
    for st in sorted(export_dir.glob("*.safetensors")):
        for k, v in load_file(str(st), device="cpu").items():
            mod = k[: -len(".weight")] if k.endswith(".weight") else ""
            if WHITELIST_LINEAR_RE.match(mod):
                if v.dtype == torch.uint8:
                    uint8_packed.append(k)
                elif hasattr(torch, "float8_e4m3fn") and v.dtype == torch.float8_e4m3fn:
                    fp8_unpacked.append(k)

    print(f"[AUDIT] Whitelisted 35 linears: uint8_packed={len(uint8_packed)}, fp8_unpacked={len(fp8_unpacked)}")
    if fp8_unpacked:
        raise RuntimeError(
            f"[TRAP: NVIDIA/Model-Optimizer#868] {len(fp8_unpacked)}/35 NVFP4 weights unpacked to float8_e4m3fn! "
            f"Upgrade nvidia-modelopt>=0.44 or use `nvfp4-llmcompressor`."
        )


def cmd_nvfp4_modelopt(args: argparse.Namespace) -> None:
    import modelopt.torch.quantization as mtq
    from modelopt.torch.export import export_hf_checkpoint
    from deepspec.modeling.dflash2 import DFlash2DraftModel

    device = "cuda:0"
    draft = DFlash2DraftModel.from_pretrained(
        args.checkpoint, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device).eval()
    strip_training_heads_for_export(draft)

    batches = build_target_tap_calib_batches(
        target_model_path=args.target_model,
        calib_jsonl=args.calib_jsonl,
        layer_ids=list(draft.target_layer_ids),
        block_size=int(draft.block_size),
        mask_token_id=int(draft.mask_token_id),
        num_samples=args.num_calib_samples,
        seq_len=args.calib_seq_len,
    )

    def forward_loop(m: nn.Module) -> None:
        with torch.inference_mode():
            for b in batches:
                m.forward_backbone(
                    position_ids=b["position_ids"].to(device),
                    noise_embedding=b["noise_embedding"].to(device),
                    target_hidden_states=b["target_hidden_states"].to(device),
                )

    draft = mtq.quantize(draft, build_modelopt_cfg(args.mode), forward_loop=forward_loop)
    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    export_hf_checkpoint(draft, dtype=None, export_dir=str(out_dir))
    restore_radixark_serving_contract(out_dir)
    audit_modelopt_nvfp4_packing(out_dir)
    print(f"[OK] Exported packed-uint8 ModelOpt NVFP4 drafter to {out_dir}")


def cmd_nvfp4_llmcompressor(args: argparse.Namespace) -> None:
    from datasets import Dataset
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import QuantizationModifier
    from deepspec.modeling.dflash2 import DFlash2DraftModel

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = DFlash2DraftModel.from_pretrained(
        args.checkpoint, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device).eval()
    strip_training_heads_for_export(model)

    non_whitelisted = [
        name
        for name, mod in model.named_modules()
        if isinstance(mod, (nn.Linear, nn.Embedding)) and not WHITELIST_LINEAR_RE.match(name)
    ]
    scheme = "NVFP4A16" if args.mode == "w4a16" else "NVFP4"
    recipe = QuantizationModifier(
        targets="Linear",
        scheme=scheme,
        ignore=sorted(set([*LLM_COMPRESSOR_BF16_IGNORE, *non_whitelisted])),
    )
    if scheme == "NVFP4A16":
        oneshot(model=model, recipe=recipe)
    else:
        rows = [
            json.loads(line)
            for line in pathlib.Path(args.calib_jsonl).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ][: args.num_calib_samples]
        oneshot(
            model=model,
            dataset=Dataset.from_list(rows),
            recipe=recipe,
            max_seq_length=args.calib_seq_len,
            num_calibration_samples=len(rows),
        )

    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir), safe_serialization=True)
    restore_radixark_serving_contract(out_dir)
    print(f"[OK] Exported `{scheme}` (`compressed-tensors`) drafter to {out_dir}")


def cmd_smoke_test_al(args: argparse.Namespace) -> None:
    """10-prompt greedy acceptance-length gate using native DeepSpec `generate_decoding_sample`."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
    from deepspec.data.parser import encode_chat_messages
    from deepspec.eval.base_evaluator import (
        DraftProposal,
        generate_decoding_sample,
        resolve_stop_token_ids,
    )
    from deepspec.modeling.dflash2 import DFlash2DraftModel
    from deepspec.modeling.dspark.common import extract_context_feature

    prompts = [
        "How many positive whole-number divisors does 196 have?",
        "Write a Python function to merge two sorted linked lists iteratively.",
        "Solve for x: 3^(2x - 1) = 27^(x - 2).",
        "Explain why grouped query attention reduces KV-cache memory bandwidth.",
        "Compute the sum of the first 25 odd positive integers and prove the formula.",
        "Write a binary search implementation in Rust returning Option<usize>.",
        "Find the determinant of [[4, 1, 2], [0, 3, -1], [2, 2, 5]].",
        "What happens during a TCP three-way handshake when the SYN-ACK is dropped?",
        "Derive the time complexity of building a binary heap bottom-up.",
        "If a fair coin is flipped 8 times, what is the probability of exactly 3 heads?",
    ][: args.num_prompts]

    tokenizer = AutoTokenizer.from_pretrained(args.target_model, trust_remote_code=True)
    target = AutoModelForCausalLM.from_pretrained(
        args.target_model, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    ).eval()
    draft = DFlash2DraftModel.from_pretrained(
        args.checkpoint, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(target.device).eval()

    stop_ids = resolve_stop_token_ids(target, tokenizer)
    total_toks, total_steps = 0, 0

    for i, p in enumerate(prompts):
        inp = encode_chat_messages(
            tokenizer, [{"role": "user", "content": p}], add_generation_prompt=True, enable_thinking=True
        ).to(target.device)

        def init_ctx(initial_output, **_kw):
            return SimpleNamespace(
                kv=DynamicCache(),
                th=extract_context_feature(initial_output.hidden_states, draft.target_layer_ids),
            )

        def propose(context, output_ids, position_ids, start, **_kw):
            d_ids = torch.full((1, draft.block_size), draft.mask_token_id, dtype=torch.long, device=output_ids.device)
            d_ids[0, 0] = output_ids[0, start]
            sel, probs, _ = draft.propose_block(
                draft_input_ids=d_ids,
                position_ids=position_ids,
                target_hidden_states=context.th,
                past_key_values_draft=context.kv,
                start=start,
                temperature=0.0,
                embed_tokens=target.get_input_embeddings(),
                output_head=target.get_output_embeddings(),
            )
            return DraftProposal(
                draft_token_count=draft.proposal_len,
                verify_input_ids=torch.cat([d_ids[:, :1], sel], dim=1),
                draft_probs=probs,
            )

        def update(context, verification):
            v_th = extract_context_feature(verification.target_output.hidden_states, draft.target_layer_ids)
            context.th = v_th[:, : verification.accepted_draft_tokens + 1, :]

        res = generate_decoding_sample(
            target_model=target,
            input_ids=inp,
            max_new_tokens=args.max_new_tokens,
            max_proposal_tokens=draft.proposal_len,
            temperature=0.0,
            stop_token_ids=stop_ids,
            init_context=init_ctx,
            propose=propose,
            update=update,
        )
        steps = int(res.verify_count)
        toks = sum(res.acceptance_lengths)
        total_toks += toks
        total_steps += steps
        print(f"  Prompt {i + 1:2d}: verify_steps={steps:3d}, accepted_total={toks:4d}, AL={toks / max(steps, 1):.3f}")

    pooled_al = total_toks / max(total_steps, 1)
    print(f"[SMOKE] Pooled Greedy AL = {pooled_al:.3f} (gate >= {args.min_al:.3f})")
    if pooled_al < args.min_al:
        raise SystemExit(f"[FAIL] Pooled Greedy AL {pooled_al:.3f} < {args.min_al:.3f}!")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    p_aud = sub.add_parser("audit-whitelist")
    p_aud.set_defaults(func=cmd_audit_whitelist)

    p_fp8 = sub.add_parser("fp8")
    p_fp8.add_argument("--checkpoint", required=True)
    p_fp8.add_argument("--output-dir", required=True)
    p_fp8.add_argument("--min-cosine", type=float, default=0.9990)
    p_fp8.set_defaults(func=cmd_fp8)

    p_mo = sub.add_parser("nvfp4-modelopt")
    p_mo.add_argument("--checkpoint", required=True)
    p_mo.add_argument("--target-model", default="RadixArk/Qwen4-35B-A3B-NVFP4")
    p_mo.add_argument("--calib-jsonl", required=True)
    p_mo.add_argument("--mode", choices=["w4a16", "w4a4"], default="w4a16")
    p_mo.add_argument("--num-calib-samples", type=int, default=512)
    p_mo.add_argument("--calib-seq-len", type=int, default=2048)
    p_mo.add_argument("--output-dir", required=True)
    p_mo.set_defaults(func=cmd_nvfp4_modelopt)

    p_lc = sub.add_parser("nvfp4-llmcompressor")
    p_lc.add_argument("--checkpoint", required=True)
    p_lc.add_argument("--mode", choices=["w4a16", "w4a4"], default="w4a16")
    p_lc.add_argument("--calib-jsonl", default=None)
    p_lc.add_argument("--num-calib-samples", type=int, default=512)
    p_lc.add_argument("--calib-seq-len", type=int, default=2048)
    p_lc.add_argument("--output-dir", required=True)
    p_lc.set_defaults(func=cmd_nvfp4_llmcompressor)

    p_sm = sub.add_parser("smoke-test-al")
    p_sm.add_argument("--checkpoint", required=True)
    p_sm.add_argument("--target-model", default="Qwen/Qwen4-35B-A3B")
    p_sm.add_argument("--num-prompts", type=int, default=10)
    p_sm.add_argument("--max-new-tokens", type=int, default=256)
    p_sm.add_argument("--min-al", type=float, default=3.5)
    p_sm.set_defaults(func=cmd_smoke_test_al)
    return p


if __name__ == "__main__":
    cli = build_parser().parse_args()
    cli.func(cli)
