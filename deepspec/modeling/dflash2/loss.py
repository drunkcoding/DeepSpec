"""Unified DeepSpec + DFlash2 training objective (Decayed CE + Exact Rejection L1 + Strict Top-K Selector CE)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F

from deepspec.utils.metrics import add_metric


@dataclass
class DFlash2ForwardOutput:
    """Outputs of one packed multi-anchor `Qwen3DFlash2Model` training step."""

    # Unary logits over proposal slots 1..block_size-1: `[B, num_anchors, P, V]` (`P = block_size - 1 = 7`)
    unary_logits: torch.Tensor
    # Candidate selector K-way transition scores: `[B, num_anchors, P, K]`
    selector_scores: torch.Tensor
    # Candidate token IDs selected from unary Top-K: `[B, num_anchors, P, K]`
    candidate_ids: torch.Tensor
    # Gold target token IDs at proposal slots: `[B, num_anchors, P]`
    target_ids: torch.Tensor
    # Prefix-monotonic valid supervision mask (`cumprod`): `[B, num_anchors, P]`
    eval_mask: torch.Tensor
    # Valid anchor-block mask: `[B, num_anchors]`
    block_keep_mask: torch.Tensor
    # Optional aligned target verifier logits `[B, num_anchors, P, V]` (for exact L1 / tau_probabilistic)
    aligned_target_logits: Optional[torch.Tensor] = None
    # Optional confidence head logits `[B, num_anchors, P]`
    confidence_pred: Optional[torch.Tensor] = None


def compute_selector_alpha_schedule(
    *,
    base_alpha: float,
    global_step: int,
    max_train_steps: int,
    warmup_ratio: float = 0.0005,
    ramp_ratio: float = 0.0005,
) -> float:
    """
    SpecForge-style selector warmup & linear ramp:
    Holds selector loss weight at 0 during early unary trunk stabilization while keeping
    selector parameters inside the FSDP autograd graph (multiplying selector loss by `0.0`).
    """
    if base_alpha <= 0.0 or max_train_steps <= 0:
        return float(base_alpha)
    warmup_steps = int(round(max_train_steps * warmup_ratio))
    ramp_steps = int(round(max_train_steps * ramp_ratio))
    if global_step < warmup_steps:
        return 0.0
    if ramp_steps <= 0 or global_step >= warmup_steps + ramp_steps:
        return float(base_alpha)
    return float(base_alpha) * float(global_step - warmup_steps) / float(ramp_steps)


def _all_reduce_denominators(
    denoms: dict[str, torch.Tensor],
    *,
    world_size: int,
) -> dict[str, torch.Tensor]:
    reduced: dict[str, torch.Tensor] = {}
    for k, v in denoms.items():
        t = v.detach().clone()
        if world_size > 1 and dist.is_initialized():
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
        reduced[k] = t
    return reduced


def compute_dflash2_loss(
    *,
    outputs: DFlash2ForwardOutput,
    loss_decay_gamma: Optional[float] = 4.0,
    ce_loss_alpha: float = 1.0,
    l1_loss_alpha: float = 0.0,
    selector_loss_alpha: float = 1.0,
    selector_miss_policy: str = "strict",
    confidence_head_alpha: float = 0.0,
    effective_selector_alpha: Optional[float] = None,
) -> torch.Tensor:
    """
    Compute globally normalized compound DFlash2 + DeepSpec loss:
      1) Exponentially decayed (`exp(-pos / gamma)`) unary Cross-Entropy
      2) Optional DeepSpec exact rejection-sampling Total-Variation / L1 loss (`||p_draft - p_target||_1`)
         + live closed-form `tau_probabilistic` and `accept_rate@pos` metrics
      3) Teacher-forced K-way Selector Cross-Entropy (`strict` masks out unary Top-K misses;
         `replace` swaps weakest unary candidate for gold target)
      4) Optional DeepSpec `AcceptRatePredictor` confidence BCE loss
    """
    unary_logits = outputs.unary_logits
    sel_scores = outputs.selector_scores
    cand_ids = outputs.candidate_ids
    target_ids = outputs.target_ids
    eval_mask = outputs.eval_mask
    block_keep_mask = outputs.block_keep_mask

    _, _, prop_len, vocab_size = unary_logits.shape
    top_k = sel_scores.size(-1)
    device = unary_logits.device

    # 1) Per-slot exponential decay weights: pos 0..prop_len-1 -> exp(-pos / gamma) (arXiv:2602.06036 Eq. 4)
    weight_mask = eval_mask.to(torch.float32)
    if loss_decay_gamma is not None and float(loss_decay_gamma) > 0.0:
        positions = torch.arange(prop_len, device=device, dtype=torch.float32).view(1, 1, -1)
        weight_mask = weight_mask * torch.exp(-positions / float(loss_decay_gamma))

    # 2) Unary CE loss
    ce_per_tok = F.cross_entropy(
        unary_logits.reshape(-1, vocab_size).float(),
        target_ids.reshape(-1).long(),
        reduction="none",
    )
    ce_num = (ce_per_tok * weight_mask.reshape(-1)).sum()
    ce_den = weight_mask.sum()
    zero = ce_num.new_zeros(())

    # 3) DeepSpec exact rejection-sampling L1 term & closed-form tau_probabilistic
    aligned_target = outputs.aligned_target_logits
    accept_rate_3d: Optional[torch.Tensor] = None
    if aligned_target is not None:
        draft_probs = torch.softmax(unary_logits.float(), dim=-1)
        target_probs = torch.softmax(aligned_target.float(), dim=-1)
        l1_per_tok = (draft_probs - target_probs).abs().sum(dim=-1)
        accept_rate_3d = (1.0 - 0.5 * l1_per_tok).clamp(0.0, 1.0)
        l1_num = (l1_per_tok * weight_mask).sum() if l1_loss_alpha > 0 else zero
        l1_den = ce_den if l1_loss_alpha > 0 else zero
    else:
        if l1_loss_alpha > 0:
            raise ValueError("aligned_target_logits is required when l1_loss_alpha > 0")
        l1_num, l1_den = zero, zero

    # 4) Predecessor-conditioned K-way Selector CE (`strict` vs `replace`)
    match_mask = cand_ids == target_ids.unsqueeze(-1)  # [B, N, P, K]
    in_topk = match_mask.any(dim=-1)                   # [B, N, P]

    if selector_miss_policy == "strict":
        gold_k_idx = match_mask.to(torch.int64).argmax(dim=-1)
        sel_weight_mask = weight_mask * in_topk.to(torch.float32)
        sel_ce_per_tok = F.cross_entropy(
            sel_scores.reshape(-1, top_k).float(),
            gold_k_idx.reshape(-1),
            reduction="none",
        )
        # Keep zero-weighted parameters connected to autograd graph during warmup / misses
        sel_num = (sel_ce_per_tok * sel_weight_mask.reshape(-1)).sum() + (sel_scores.sum() * 0.0)
        sel_den = sel_weight_mask.sum()
    elif selector_miss_policy == "replace":
        # Swap weakest unary candidate (last argmin slot) with gold target when missed
        weakest_idx = sel_scores.detach().argmin(dim=-1, keepdim=True)
        gold_gather = F.cross_entropy(
            unary_logits.reshape(-1, vocab_size).float(),
            target_ids.reshape(-1).long(),
            reduction="none",
        ).reshape_as(target_ids)
        del gold_gather
        gold_unary = unary_logits.float().gather(-1, target_ids.long().unsqueeze(-1))
        patched_scores = sel_scores.float().clone()
        miss_unsq = (~in_topk).unsqueeze(-1)
        patched_scores.scatter_(
            -1,
            weakest_idx,
            torch.where(miss_unsq, gold_unary, patched_scores.gather(-1, weakest_idx)),
        )
        patched_match = cand_ids.clone()
        patched_match.scatter_(
            -1,
            weakest_idx,
            torch.where(miss_unsq, target_ids.unsqueeze(-1), patched_match.gather(-1, weakest_idx)),
        )
        gold_k_idx = (patched_match == target_ids.unsqueeze(-1)).to(torch.int64).argmax(dim=-1)
        sel_ce_per_tok = F.cross_entropy(
            patched_scores.reshape(-1, top_k),
            gold_k_idx.reshape(-1),
            reduction="none",
        )
        sel_num = (sel_ce_per_tok * weight_mask.reshape(-1)).sum()
        sel_den = weight_mask.sum()
    else:
        raise ValueError(f"Unsupported selector_miss_policy: {selector_miss_policy!r}")

    # 5) Optional DeepSpec Confidence Head BCE + Calibration Diagnostics
    has_conf = outputs.confidence_pred is not None and confidence_head_alpha > 0.0
    conf_abs_err_num = zero
    conf_bias_num = zero
    conf_cumprod_bias_num = zero
    if has_conf:
        if accept_rate_3d is None:
            raise ValueError("aligned_target_logits required when confidence head is enabled")
        conf_err = (
            F.binary_cross_entropy_with_logits(
                outputs.confidence_pred.float(),
                accept_rate_3d.detach(),
                reduction="none",
            )
            * weight_mask
        )
        conf_num = conf_err.sum()
        conf_den = ce_den
        with torch.no_grad():
            conf_probs = outputs.confidence_pred.float().sigmoid()
            raw_diff = conf_probs - accept_rate_3d
            conf_abs_err_num = (raw_diff.abs() * weight_mask).sum()
            conf_bias_num = (raw_diff * weight_mask).sum()
            v_mask = eval_mask.to(torch.float32)
            pred_prefix = (conf_probs * v_mask).cumprod(dim=-1)
            tgt_prefix = (accept_rate_3d * v_mask).cumprod(dim=-1)
            conf_cumprod_bias_num = ((pred_prefix - tgt_prefix) * weight_mask).sum()
    else:
        conf_num = (
            outputs.confidence_pred.float().sum() * 0.0
            if outputs.confidence_pred is not None
            else zero
        )
        conf_den = zero

    # 6) Diagnostics & TensorBoard logging
    with torch.no_grad():
        valid_f = eval_mask.to(torch.float32)
        valid_tok_count = valid_f.sum()
        topk_hits = (in_topk.to(torch.float32) * valid_f).sum()
        sel_top1_ids = cand_ids.gather(-1, sel_scores.argmax(dim=-1, keepdim=True)).squeeze(-1)
        sel_top1_hits = ((sel_top1_ids == target_ids).to(torch.float32) * valid_f).sum()
        unary_top1_hits = ((unary_logits.argmax(dim=-1) == target_ids).to(torch.float32) * valid_f).sum()

        add_metric("unary_top1_acc", unary_top1_hits, den=valid_tok_count, tag="train")
        add_metric("unary_topK_recall", topk_hits, den=valid_tok_count, tag="train")
        add_metric("selector_top1_acc", sel_top1_hits, den=valid_tok_count, tag="train")

        if has_conf:
            add_metric("confidence_abs_error", conf_abs_err_num, den=conf_den, tag="train")
            add_metric("confidence_bias", conf_bias_num, den=conf_den, tag="train")
            add_metric("confidence_cumprod_bias", conf_cumprod_bias_num, den=conf_den, tag="train")

        if accept_rate_3d is not None:
            pos_totals = valid_f.sum(dim=(0, 1))
            valid_ar = accept_rate_3d * valid_f
            pos_ar_sums = valid_ar.sum(dim=(0, 1))
            for pos_idx in range(prop_len):
                add_metric(f"accept_rate@{pos_idx}", pos_ar_sums[pos_idx], den=pos_totals[pos_idx], tag="train")

            valid_blocks = (block_keep_mask & eval_mask.any(dim=-1)).to(torch.float32)
            tau_per_blk = valid_ar.cumprod(dim=-1).sum(dim=-1) + 1.0
            add_metric("tau_probabilistic", (tau_per_blk * valid_blocks).sum(), den=valid_blocks.sum(), tag="train")

    world_size = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1
    g_den = _all_reduce_denominators(
        {
            "ce_den": ce_den,
            "l1_den": l1_den,
            "sel_den": sel_den,
            "conf_den": conf_den,
        },
        world_size=world_size,
    )

    eff_sel_alpha = (
        float(selector_loss_alpha)
        if effective_selector_alpha is None
        else float(effective_selector_alpha)
    )

    add_metric("ce_loss", ce_num, den=ce_den, tag="train")
    add_metric("selector_loss", sel_num, den=sel_den.clamp_min(1.0), tag="train")
    if g_den["l1_den"].item() > 0:
        add_metric("l1_loss", l1_num, den=l1_den, tag="train")
    if has_conf:
        add_metric("confidence_loss", conf_num, den=conf_den, tag="train")

    ce_term = ce_num / (g_den["ce_den"] + 1e-6)
    l1_term = l1_num / (g_den["l1_den"] + 1e-6) if g_den["l1_den"].item() > 0 else zero
    # Normalize selector loss by global unary CE denominator (matching SpecForge DFlash2 normalization)
    sel_norm_den = g_den["ce_den"] if selector_miss_policy == "strict" else g_den["sel_den"]
    sel_term = sel_num / (sel_norm_den + 1e-6)
    conf_term = conf_num / (g_den["conf_den"] + 1e-6) if has_conf else conf_num

    total_global_loss = (
        float(ce_loss_alpha) * ce_term
        + float(l1_loss_alpha) * l1_term
        + eff_sel_alpha * sel_term
        + float(confidence_head_alpha) * conf_term
    ) * world_size

    local_loss_est = (
        float(ce_loss_alpha) * (ce_num / (ce_den + 1e-6))
        + eff_sel_alpha * (sel_num / (ce_den + 1e-6))
    )
    add_metric("loss", local_loss_est.detach(), reduction="mean", tag="train")
    return total_global_loss


__all__ = [
    "DFlash2ForwardOutput",
    "compute_dflash2_loss",
    "compute_selector_alpha_schedule",
]
