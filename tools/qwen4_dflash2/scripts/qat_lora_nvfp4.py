#!/usr/bin/env python3
"""
Self-Contained 1-Epoch On-Policy NVFP4 QAT-LoRA Fine-Tuning for DeepSpec DFlash2.

Imports strictly from `deepspec.modeling.dflash2` and `deepspec.modeling.dspark.common`
(zero external `dflash` repo dependency). Wraps the 35 whitelisted decoder Linears in
Blackwell NVFP4 (`group_size=16` E2M1 + `float8_e4m3fn` micro-block scale STE) on
`W_0 + (alpha/r) * B @ A`, optimizes DeepSpec compound loss (Decayed CE + forward-KL/L1 +
strict Top-16 selector CE), and folds back into a clean 81-tensor BF16 checkpoint.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import sys

import torch
from torch import nn
from torch.nn import functional as F

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from quantize_dflash2 import WHITELIST_LINEAR_RE  # noqa: E402
from verify_taps_and_sanitize import (  # noqa: E402
    CANONICAL_QWEN4_DFLASH2_CONFIG,
    sanitize_state_dict,
)

E2M1_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
E2M1_MAX = 6.0
FP8_E4M3_MAX = 448.0
NVFP4_GROUP_SIZE = 16


def nvfp4_fake_quant_ste(x: torch.Tensor, group_size: int = NVFP4_GROUP_SIZE) -> torch.Tensor:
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


class QATLoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 32.0, mode: str = "w4a16") -> None:
        super().__init__()
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.scaling = alpha / float(rank)
        self.mode = mode
        self.base_weight = nn.Parameter(base.weight.detach().clone(), requires_grad=False)
        self.lora_a = nn.Parameter(torch.empty((rank, self.in_features), device=base.weight.device, dtype=torch.bfloat16))
        self.lora_b = nn.Parameter(torch.zeros((self.out_features, rank), device=base.weight.device, dtype=torch.bfloat16))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def merged_weight(self) -> torch.Tensor:
        delta = torch.matmul(self.lora_b.float(), self.lora_a.float()) * self.scaling
        return (self.base_weight.float() + delta).to(self.base_weight.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_fq = nvfp4_fake_quant_ste(self.merged_weight())
        x_in = nvfp4_fake_quant_ste(x) if self.mode == "w4a4" else x
        return F.linear(x_in, w_fq, None)

    @torch.no_grad()
    def to_merged_linear(self) -> nn.Linear:
        lin = nn.Linear(self.in_features, self.out_features, bias=False, device=self.base_weight.device, dtype=self.base_weight.dtype)
        lin.weight.copy_(self.merged_weight())
        return lin


def inject_qat_lora(model: nn.Module, rank: int = 16, alpha: float = 32.0, mode: str = "w4a16") -> list[str]:
    for p in model.parameters():
        p.requires_grad_(False)
    replaced: list[str] = []
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and WHITELIST_LINEAR_RE.match(name):
            parent_path, attr = name.rsplit(".", 1)
            setattr(model.get_submodule(parent_path), attr, QATLoRALinear(mod, rank=rank, alpha=alpha, mode=mode))
            replaced.append(name)
    if len(replaced) != 35:
        raise AssertionError(f"Expected 35 whitelisted linears, wrapped {len(replaced)}")
    return sorted(replaced)


def merge_qat_lora(model: nn.Module) -> int:
    count = 0
    for name, mod in list(model.named_modules()):
        if isinstance(mod, QATLoRALinear):
            parent_path, attr = name.rsplit(".", 1)
            setattr(model.get_submodule(parent_path), attr, mod.to_merged_linear())
            count += 1
    return count


def cmd_train(args: argparse.Namespace) -> None:
    import random
    import torch.distributed as dist
    from safetensors.torch import save_file
    from torch.nn.parallel import DistributedDataParallel as DDP
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from deepspec.data.online_tap_dataset import (
        mask_all_but_last_assistant_turn,
        normalize_record_conversations,
    )
    from deepspec.data.parser import preprocess_record
    from deepspec.modeling.dflash2 import Qwen3DFlash2Model, compute_dflash2_loss
    from deepspec.modeling.dspark.common import extract_context_feature

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = world_size > 1
    if is_ddp:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    is_main = (not is_ddp) or (dist.get_rank() == 0)

    tokenizer = AutoTokenizer.from_pretrained(args.target_model, trust_remote_code=True)
    target = AutoModelForCausalLM.from_pretrained(
        args.target_model,
        dtype=torch.bfloat16,
        device_map={"": device} if is_ddp else "auto",
        trust_remote_code=True,
    ).eval()
    for p in target.parameters():
        p.requires_grad_(False)

    draft = Qwen3DFlash2Model.from_pretrained(
        args.checkpoint,
        dtype=torch.bfloat16,
        attn_implementation="flex_attention" if torch.cuda.is_available() else "eager",
    ).to(device)
    draft.num_anchors = int(args.anchors_per_seq)
    draft.initialize_embeddings_and_head(
        embed_tokens=target.get_input_embeddings(),
        lm_head=target.get_output_embeddings(),
        freeze=True,
    )
    inject_qat_lora(draft, rank=args.lora_rank, alpha=args.lora_alpha, mode=args.mode)

    trainable = [p for p in draft.parameters() if p.requires_grad]
    if is_main:
        print(f"[QAT-LoRA] Trainable LoRA parameters: {sum(p.numel() for p in trainable):,} across 35 linears.")

    train_mod: nn.Module = DDP(draft, device_ids=[local_rank]) if is_ddp else draft
    train_mod.train()

    rows = [
        json.loads(line)
        for line in pathlib.Path(args.train_jsonl).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.max_samples > 0:
        rows = rows[: args.max_samples]
    shard = rows[local_rank::world_size]
    rng = random.Random(args.seed + local_rank)

    total_steps = max(1, math.ceil(len(shard) * args.epochs / args.grad_accum))
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warmup_steps
        if s < warmup_steps
        else 0.1 + 0.45 * (1.0 + math.cos(math.pi * min((s - warmup_steps) / max(1, total_steps - warmup_steps), 1.0))),
    )

    opt_step = 0
    opt.zero_grad(set_to_none=True)
    for ep in range(args.epochs):
        rng.shuffle(shard)
        for idx, raw_row in enumerate(shard):
            rec = normalize_record_conversations(raw_row)
            proc = preprocess_record(rec, tokenizer=tokenizer, chat_template="qwen4", max_length=args.max_seq_len)
            inp = proc["input_ids"].unsqueeze(0).to(target.device)
            lmask = mask_all_but_last_assistant_turn(proc["loss_mask"]).unsqueeze(0).to(device)
            if inp.shape[1] < 24 or int(lmask.sum().item()) < 8:
                continue

            with torch.no_grad():
                t_out = target(inp, output_hidden_states=True, use_cache=False)
                th = extract_context_feature(t_out.hidden_states, draft.target_layer_ids).to(device, torch.bfloat16)
                tl = t_out.hidden_states[-1].to(device, torch.bfloat16)

            fwd_out = train_mod(
                input_ids=inp.to(device),
                target_hidden_states=th,
                loss_mask=lmask,
                target_last_hidden_states=tl,
            )
            loss = compute_dflash2_loss(
                outputs=fwd_out,
                loss_decay_gamma=args.decay_gamma,
                ce_loss_alpha=1.0,
                l1_loss_alpha=args.l1_loss_alpha,
                selector_loss_alpha=args.selector_loss_alpha,
                selector_miss_policy="strict",
            )
            (loss / args.grad_accum).backward()

            if (idx + 1) % args.grad_accum == 0 or (idx + 1) == len(shard):
                torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1
                if is_main and (opt_step % args.log_every == 0 or opt_step == 1):
                    print(f"  [Epoch {ep + 1}/{args.epochs} | Step {opt_step}/{total_steps}] loss={loss.item():.4f}")

    if is_main:
        assert merge_qat_lora(draft) == 35
        src_cfg = json.loads((pathlib.Path(args.checkpoint) / "config.json").read_text())
        merged_cfg = {**src_cfg, **CANONICAL_QWEN4_DFLASH2_CONFIG}
        clean_sd = sanitize_state_dict(draft.cpu().state_dict(), cfg=merged_cfg, strict_qwen4_check=True)
        out_dir = pathlib.Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        save_file(clean_sd, str(out_dir / "model.safetensors"), metadata={"format": "pt", "producer": "deepspec_qat_lora"})
        (out_dir / "config.json").write_text(json.dumps(merged_cfg, indent=2) + "\n")
        print(f"[OK] Exported merged 81-tensor BF16 QAT-LoRA checkpoint to {out_dir}")

    if is_ddp:
        dist.destroy_process_group()


def cmd_self_test(_: argparse.Namespace) -> None:
    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
    from deepspec.modeling.dflash2 import Qwen3DFlash2Model, compute_dflash2_loss

    torch.manual_seed(42)
    mini_cfg = {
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
        "num_anchors": 4,
        "selector_rank": 32,
    }
    draft = Qwen3DFlash2Model(Qwen3Config(**mini_cfg)).to(torch.bfloat16)
    wrapped = inject_qat_lora(draft, rank=8, alpha=16.0, mode="w4a16")
    assert len(wrapped) == 35

    inp = torch.randint(0, 500, (1, 32))
    lmask = torch.zeros((1, 32), dtype=torch.uint8)
    lmask[:, 8:30] = 1
    th = torch.randn(1, 32, 5 * 128, dtype=torch.bfloat16) * 0.02
    tl = torch.randn(1, 32, 128, dtype=torch.bfloat16) * 0.02

    fwd_out = draft(input_ids=inp, target_hidden_states=th, loss_mask=lmask, target_last_hidden_states=tl)
    loss = compute_dflash2_loss(outputs=fwd_out, l1_loss_alpha=0.15)
    loss.backward()

    grad_sum = sum(
        p.grad.float().norm().item() for p in draft.parameters() if p.requires_grad and p.grad is not None
    )
    assert grad_sum > 0.0
    assert merge_qat_lora(draft) == 35
    clean_sd = sanitize_state_dict(draft.state_dict(), cfg=mini_cfg, strict_qwen4_check=False)
    assert len(clean_sd) == 81
    print("[PASS] DeepSpec native NVFP4 QAT-LoRA STE & 81-tensor merge self-test passed!")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    p_tr = sub.add_parser("train")
    p_tr.add_argument("--checkpoint", required=True)
    p_tr.add_argument("--target-model", default="RadixArk/Qwen4-35B-A3B-NVFP4")
    p_tr.add_argument("--train-jsonl", required=True)
    p_tr.add_argument("--output-dir", required=True)
    p_tr.add_argument("--mode", choices=["w4a16", "w4a4"], default="w4a16")
    p_tr.add_argument("--lora-rank", type=int, default=16)
    p_tr.add_argument("--lora-alpha", type=float, default=32.0)
    p_tr.add_argument("--epochs", type=int, default=1)
    p_tr.add_argument("--lr", type=float, default=1e-4)
    p_tr.add_argument("--weight-decay", type=float, default=0.01)
    p_tr.add_argument("--warmup-ratio", type=float, default=0.05)
    p_tr.add_argument("--grad-accum", type=int, default=8)
    p_tr.add_argument("--max-grad-norm", type=float, default=1.0)
    p_tr.add_argument("--max-seq-len", type=int, default=4096)
    p_tr.add_argument("--anchors-per-seq", type=int, default=64)
    p_tr.add_argument("--decay-gamma", type=float, default=4.0)
    p_tr.add_argument("--l1-loss-alpha", type=float, default=0.15)
    p_tr.add_argument("--selector-loss-alpha", type=float, default=1.0)
    p_tr.add_argument("--max-samples", type=int, default=10_000)
    p_tr.add_argument("--seed", type=int, default=42)
    p_tr.add_argument("--log-every", type=int, default=20)
    p_tr.set_defaults(func=cmd_train)

    p_st = sub.add_parser("self-test")
    p_st.set_defaults(func=cmd_self_test)
    return p


if __name__ == "__main__":
    cli = build_parser().parse_args()
    cli.func(cli)
