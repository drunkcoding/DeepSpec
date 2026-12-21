"""MoE-128 -> Dense-MLA SwiGLU & VanillaMarkov -> RNNHead Warm-Start Distillation for DeepSeekV41DSparkModel."""

from __future__ import annotations

import json
import math
import os
import pathlib
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from safetensors import safe_open

from deepspec.modeling.dspark.markov_head import GatedMarkovHead, RNNHead, VanillaMarkov
from .config import DeepSeekV41DSparkConfig
from .modeling import DeepSeekSwiGLUMLP, DeepSeekV41DSparkModel


def _normalize_loaded_sidecar_key(k: str) -> str:
    if k == "markov_head.w1.weight" or k == "markov_head.embed.weight":
        return "markov_head.markov_w1.weight"
    if k == "markov_head.w2.weight" or k == "markov_head.head.weight":
        return "markov_head.markov_w2.weight"
    return k


def _load_sidecar_tensors(sidecar_dir_or_file: str) -> dict[str, torch.Tensor]:
    path = pathlib.Path(sidecar_dir_or_file)
    st_file = path / "model.safetensors" if path.is_dir() else path
    if not st_file.exists():
        raise FileNotFoundError(f"Missing MoE DSpark sidecar safetensors at `{st_file}`")

    tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(st_file), framework="pt", device="cpu") as sf:
        for k in sf.keys():
            tensors[_normalize_loaded_sidecar_key(k)] = sf.get_tensor(k)
    return tensors


def _resolve_ffn_prefix(moe_sd: dict[str, torch.Tensor], layer_idx: int) -> str:
    if f"layers.{layer_idx}.ffn.gate.weight" in moe_sd:
        return f"layers.{layer_idx}.ffn"
    return f"layers.{layer_idx}.mlp"


def _get_expert_triple(
    moe_sd: dict[str, torch.Tensor],
    expert_prefix: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    if f"{expert_prefix}.w1.weight" in moe_sd:
        return (
            moe_sd[f"{expert_prefix}.w1.weight"],
            moe_sd[f"{expert_prefix}.w3.weight"],
            moe_sd[f"{expert_prefix}.w2.weight"],
        )
    if f"{expert_prefix}.gate_proj.weight" in moe_sd:
        return (
            moe_sd[f"{expert_prefix}.gate_proj.weight"],
            moe_sd[f"{expert_prefix}.up_proj.weight"],
            moe_sd[f"{expert_prefix}.down_proj.weight"],
        )
    return None


def _clamped_swiglu_act(
    x: torch.Tensor,
    g_w: torch.Tensor,
    u_w: torch.Tensor,
    swiglu_limit: float = 10.0,
) -> torch.Tensor:
    g = x @ g_w.T
    u = x @ u_w.T
    if swiglu_limit > 0.0:
        g = g.clamp(max=swiglu_limit)
        u = u.clamp(min=-swiglu_limit, max=swiglu_limit)
    return F.silu(g) * u


def _allocate_expert_ranks_hamilton(
    weights: torch.Tensor,
    total_budget: int,
    caps: list[int] | None = None,
) -> list[int]:
    """
    Water-filling capacity-capped Hamilton apportionment: allocate integer neuron budgets
    `0 <= r_e <= cap_e` across routed experts such that `sum_e r_e == min(total_budget, sum_e cap_e)`.
    """
    n = int(weights.numel())
    if total_budget <= 0 or n == 0:
        return [0] * n

    eff_caps = [int(c) for c in caps] if caps is not None else [total_budget] * n
    target_total = min(int(total_budget), sum(max(0, c) for c in eff_caps))
    if target_total <= 0:
        return [0] * n

    alloc = [0] * n
    free_idx = [i for i in range(n) if eff_caps[i] > 0]
    rem_budget = target_total
    w_cpu = weights.detach().float().clamp_min(0.0).cpu()

    while free_idx and rem_budget > 0:
        sub_w = torch.tensor([float(w_cpu[i].item()) for i in free_idx], dtype=torch.float64)
        w_sum = float(sub_w.sum().item())
        if w_sum <= 1e-12:
            exact = torch.full((len(free_idx),), rem_budget / float(len(free_idx)), dtype=torch.float64)
        else:
            exact = (sub_w / w_sum) * float(rem_budget)

        saturated = [pos for pos, idx in enumerate(free_idx) if exact[pos].item() >= eff_caps[idx]]
        if not saturated:
            floors = torch.floor(exact).to(torch.long)
            rems = exact - floors.to(torch.float64)
            for pos, idx in enumerate(free_idx):
                alloc[idx] = int(floors[pos].item())
            shortfall = rem_budget - sum(int(floors[pos].item()) for pos in range(len(free_idx)))
            if shortfall > 0:
                order = torch.argsort(rems, descending=True).tolist()
                for pos in order:
                    if shortfall <= 0:
                        break
                    idx = free_idx[pos]
                    if alloc[idx] < eff_caps[idx]:
                        alloc[idx] += 1
                        shortfall -= 1
            rem_budget = shortfall
            break

        for pos in saturated:
            idx = free_idx[pos]
            alloc[idx] = eff_caps[idx]
            rem_budget -= eff_caps[idx]
        sat_set = {free_idx[pos] for pos in saturated}
        free_idx = [idx for idx in free_idx if idx not in sat_set]

    if rem_budget > 0:
        for idx in range(n):
            spare = eff_caps[idx] - alloc[idx]
            if spare > 0:
                take = min(rem_budget, spare)
                alloc[idx] += take
                rem_budget -= take
                if rem_budget == 0:
                    break
    return alloc


def _svd_fuse_collinear_expert_neurons(
    g_w: torch.Tensor,
    u_w: torch.Tensor,
    d_w: torch.Tensor,
    scores: torch.Tensor,
    target_rank: int,
    cosine_threshold: float = 0.85,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n_neurons = g_w.size(0)
    if target_rank >= n_neurons:
        return g_w[:target_rank].clone(), u_w[:target_rank].clone(), d_w[:, :target_rank].clone()

    pool_size = min(n_neurons, max(target_rank, min(n_neurons, target_rank * 2)))
    _, top_idx = torch.topk(scores, k=pool_size, largest=True, sorted=True)

    anchor_idx = top_idx[:target_rank]
    g_anc = g_w[anchor_idx].float().clone()
    u_anc = u_w[anchor_idx].float().clone()
    d_anc = d_w[:, anchor_idx].float().clone()

    if pool_size > target_rank and cosine_threshold < 1.0:
        tail_idx = top_idx[target_rank:]
        g_tail = g_w[tail_idx].float()
        u_tail = u_w[tail_idx].float()
        d_tail = d_w[:, tail_idx].float()

        anc_norms = g_anc.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        tail_norms = g_tail.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        cos_sim = (g_tail / tail_norms) @ (g_anc / anc_norms).T
        best_cos, best_anc = cos_sim.max(dim=-1)

        matched_mask = best_cos >= float(cosine_threshold)
        if bool(matched_mask.any().item()):
            matched_tail_pos = torch.nonzero(matched_mask, as_tuple=False).squeeze(-1)
            by_anchor: dict[int, list[int]] = {}
            for t_pos in matched_tail_pos.tolist():
                a_pos = int(best_anc[t_pos].item())
                by_anchor.setdefault(a_pos, []).append(int(t_pos))

            for a_pos, t_positions in by_anchor.items():
                g_a_norm = float(anc_norms[a_pos, 0].item())
                d_cols = [d_anc[:, a_pos]]
                u_cols = [u_anc[a_pos]]
                g_acc = g_anc[a_pos] * scores[anchor_idx[a_pos]].item()
                w_acc = scores[anchor_idx[a_pos]].item()

                for t_pos in t_positions:
                    scale_ratio = float(tail_norms[t_pos, 0].item()) / max(1e-8, g_a_norm)
                    d_cols.append(d_tail[:, t_pos] * scale_ratio)
                    u_cols.append(u_tail[t_pos])
                    t_score = scores[tail_idx[t_pos]].item()
                    g_acc = g_acc + g_tail[t_pos] * t_score
                    w_acc += t_score

                d_mat = torch.stack(d_cols, dim=1)
                u_mat = torch.stack(u_cols, dim=1)
                q_d, r_d = torch.linalg.qr(d_mat, mode="reduced")
                q_u, r_u = torch.linalg.qr(u_mat, mode="reduced")
                core = r_d @ r_u.T
                u_c, s_c, vh_c = torch.linalg.svd(core, full_matrices=False)
                sqrt_s = math.sqrt(max(float(s_c[0].item()), 1e-12))

                d_anc[:, a_pos] = (q_d @ u_c[:, 0]) * sqrt_s
                u_anc[a_pos] = (q_u @ vh_c[0, :]) * sqrt_s
                if w_acc > 0.0:
                    g_dir = g_acc / max(1e-8, g_acc.norm().item())
                    g_anc[a_pos] = g_dir * g_a_norm

    return g_anc, u_anc, d_anc


@torch.no_grad()
def _evaluate_moe_layer_streaming(
    x: torch.Tensor,
    *,
    layer_idx: int,
    moe_sd: dict[str, torch.Tensor],
    num_routed_experts: int,
    top_k: int,
    routed_scaling_factor: float,
    router_scoring_func: str = "sqrtsoftplus",
    swiglu_limit: float = 10.0,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    device = x.device
    xf = x.float()
    prefix = _resolve_ffn_prefix(moe_sd, layer_idx)

    gate_w = moe_sd[f"{prefix}.gate.weight"].to(device=device, dtype=torch.float32)
    corr_bias = None
    for b_key in (f"{prefix}.gate.bias", f"{prefix}.e_score_correction_bias"):
        if b_key in moe_sd:
            corr_bias = moe_sd[b_key].to(device=device, dtype=torch.float32)
            break
    if corr_bias is None:
        corr_bias = torch.zeros(num_routed_experts, device=device, dtype=torch.float32)

    logits = xf @ gate_w.T
    scores = torch.sqrt(F.softplus(logits)) if router_scoring_func == "sqrtsoftplus" else torch.sigmoid(logits)
    biased = scores + corr_bias.unsqueeze(0)
    _, topk_idx = torch.topk(biased, k=int(top_k), dim=-1, sorted=False)
    topk_w = scores.gather(-1, topk_idx)
    topk_w = (topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)) * float(routed_scaling_factor)

    p_expert = torch.zeros(num_routed_experts, device=device, dtype=torch.float32)
    p_expert.scatter_add_(0, topk_idx.reshape(-1), topk_w.reshape(-1))
    p_expert /= float(xf.size(0))

    y_out = torch.zeros_like(xf)
    shared_triple = _get_expert_triple(moe_sd, f"{prefix}.shared_experts")
    if shared_triple is not None:
        sg, su, sd = (t.to(device=device, dtype=torch.float32) for t in shared_triple)
        y_out = y_out + _clamped_swiglu_act(xf, sg, su, swiglu_limit) @ sd.T

    active_experts = sorted(int(e) for e in topk_idx.unique().tolist())
    for e_id in active_experts:
        e_triple = _get_expert_triple(moe_sd, f"{prefix}.experts.{e_id}")
        if e_triple is None:
            continue
        eg, eu, ed = (t.to(device=device, dtype=torch.float32) for t in e_triple)
        match = topk_idx == e_id
        tok_mask = match.any(dim=-1)
        tok_weights = (topk_w * match.float()).sum(dim=-1, keepdim=True)[tok_mask]
        e_out = _clamped_swiglu_act(xf[tok_mask], eg, eu, swiglu_limit) @ ed.T
        y_out[tok_mask] = y_out[tok_mask] + tok_weights * e_out

    return y_out, p_expert.cpu(), active_experts


@torch.no_grad()
def distill_moe_layer_to_dense_swiglu(
    *,
    layer_idx: int,
    moe_sd: dict[str, torch.Tensor],
    dense_mlp: DeepSeekSwiGLUMLP,
    post_attn_ln_weight: torch.Tensor,
    num_routed_experts: int = 128,
    top_k: int = 3,
    routed_scaling_factor: float = 1.5,
    router_scoring_func: str = "sqrtsoftplus",
    swiglu_limit: float = 10.0,
    method: str = "svd_hybrid",
    calib_inputs: torch.Tensor | None = None,
    num_calib_samples: int = 4096,
    num_val_samples: int = 1024,
    ridge_lambda_rel: float = 0.05,
    collinear_cosine: float = 0.85,
    device: torch.device | str = "cpu",
    seed: int = 42,
) -> dict[str, Any]:
    dev = torch.device(device)
    hidden_size = int(dense_mlp.w1.in_features)
    target_inter = int(dense_mlp.w1.out_features)
    prefix = _resolve_ffn_prefix(moe_sd, layer_idx)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) + int(layer_idx) * 997)
    ln_w = post_attn_ln_weight.detach().float().to(dev)

    def _make_rms_samples(n: int) -> torch.Tensor:
        raw = torch.randn((n, hidden_size), generator=gen, dtype=torch.float32).to(dev)
        rms = torch.rsqrt(raw.pow(2).mean(dim=-1, keepdim=True) + 1e-20)
        return (raw * rms) * ln_w.unsqueeze(0)

    if calib_inputs is not None and calib_inputs.size(0) >= 64:
        all_x = calib_inputs.detach().float().to(dev)
        split = max(32, int(all_x.size(0) * 0.8))
        x_train = all_x[:split]
        x_val = all_x[split:] if split < all_x.size(0) else _make_rms_samples(max(128, num_val_samples))
    else:
        x_train = _make_rms_samples(int(num_calib_samples))
        x_val = _make_rms_samples(int(num_val_samples))

    y_train, p_expert, _ = _evaluate_moe_layer_streaming(
        x_train,
        layer_idx=layer_idx,
        moe_sd=moe_sd,
        num_routed_experts=num_routed_experts,
        top_k=top_k,
        routed_scaling_factor=routed_scaling_factor,
        router_scoring_func=router_scoring_func,
        swiglu_limit=swiglu_limit,
    )
    y_val, _, _ = _evaluate_moe_layer_streaming(
        x_val,
        layer_idx=layer_idx,
        moe_sd=moe_sd,
        num_routed_experts=num_routed_experts,
        top_k=top_k,
        routed_scaling_factor=routed_scaling_factor,
        router_scoring_func=router_scoring_func,
        swiglu_limit=swiglu_limit,
    )

    g_chunks: list[torch.Tensor] = []
    u_chunks: list[torch.Tensor] = []
    d_chunks: list[torch.Tensor] = []

    used_channels = 0
    shared_triple = _get_expert_triple(moe_sd, f"{prefix}.shared_experts")
    if shared_triple is not None:
        sg, su, sd = (t.float() for t in shared_triple)
        keep_s = min(int(sg.size(0)), target_inter)
        g_chunks.append(sg[:keep_s])
        u_chunks.append(su[:keep_s])
        d_chunks.append(sd[:, :keep_s])
        used_channels += keep_s

    routed_budget = target_inter - used_channels
    expert_energies = torch.zeros(num_routed_experts, dtype=torch.float32)
    per_expert_neuron_scores: dict[int, torch.Tensor] = {}

    x_probe = x_train[: min(512, x_train.size(0))]
    for e_id in range(num_routed_experts):
        e_triple = _get_expert_triple(moe_sd, f"{prefix}.experts.{e_id}")
        if e_triple is None:
            continue
        p_e = float(p_expert[e_id].item())
        eg, eu, ed = (t.float().to(dev) for t in e_triple)
        act_rms = _clamped_swiglu_act(x_probe, eg, eu, swiglu_limit).pow(2).mean(dim=0).sqrt()
        d_col_norm = ed.norm(dim=0)
        n_scores = (p_e * act_rms * d_col_norm).cpu()
        per_expert_neuron_scores[e_id] = n_scores
        expert_energies[e_id] = float(n_scores.sum().item())

    if routed_budget > 0:
        if method == "topk_experts":
            _, sorted_experts = torch.topk(
                p_expert, k=min(num_routed_experts, max(1, len(per_expert_neuron_scores))), largest=True
            )
            kept_mass = 0.0
            selected_e: list[int] = []
            rem = routed_budget
            for e_id in sorted_experts.tolist():
                if rem <= 0 or e_id not in per_expert_neuron_scores:
                    break
                selected_e.append(int(e_id))
                kept_mass += float(p_expert[e_id].item())
                rem -= min(rem, int(per_expert_neuron_scores[e_id].numel()))
            mass_rescale = float(routed_scaling_factor) / max(1e-6, kept_mass)
            rem = routed_budget
            for e_id in selected_e:
                e_triple = _get_expert_triple(moe_sd, f"{prefix}.experts.{e_id}")
                assert e_triple is not None
                eg, eu, ed = (t.float() for t in e_triple)
                take = min(rem, int(eg.size(0)))
                _, top_n = torch.topk(per_expert_neuron_scores[e_id], k=take, largest=True)
                w_scale = float(p_expert[e_id].item()) * mass_rescale
                g_chunks.append(eg[top_n])
                u_chunks.append(eu[top_n])
                d_chunks.append(ed[:, top_n] * w_scale)
                rem -= take

        elif method == "global_leverage":
            flat_scores = []
            flat_meta: list[tuple[int, int]] = []
            for e_id, sc in per_expert_neuron_scores.items():
                flat_scores.append(sc)
                flat_meta.extend((e_id, j) for j in range(int(sc.numel())))
            all_sc = torch.cat(flat_scores, dim=0)
            _, win_idx = torch.topk(all_sc, k=min(routed_budget, int(all_sc.numel())), largest=True)
            by_e: dict[int, list[int]] = {}
            for flat_i in win_idx.tolist():
                e_id, n_j = flat_meta[int(flat_i)]
                by_e.setdefault(e_id, []).append(n_j)
            total_kept_score = float(all_sc[win_idx].sum().item())
            total_all_score = float(all_sc.sum().item())
            energy_rescale = total_all_score / max(1e-8, total_kept_score)
            for e_id in sorted(by_e):
                n_idx = torch.tensor(by_e[e_id], dtype=torch.long)
                e_triple = _get_expert_triple(moe_sd, f"{prefix}.experts.{e_id}")
                assert e_triple is not None
                eg, eu, ed = (t.float() for t in e_triple)
                w_scale = float(p_expert[e_id].item()) * min(2.5, energy_rescale)
                g_chunks.append(eg[n_idx])
                u_chunks.append(eu[n_idx])
                d_chunks.append(ed[:, n_idx] * w_scale)

        else:
            expert_caps = [
                int(per_expert_neuron_scores[e_id].numel()) if e_id in per_expert_neuron_scores else 0
                for e_id in range(num_routed_experts)
            ]
            ranks = _allocate_expert_ranks_hamilton(expert_energies, routed_budget, caps=expert_caps)
            for e_id, r_e in enumerate(ranks):
                if r_e <= 0 or e_id not in per_expert_neuron_scores:
                    continue
                e_triple = _get_expert_triple(moe_sd, f"{prefix}.experts.{e_id}")
                assert e_triple is not None
                eg, eu, ed = (t.float() for t in e_triple)
                ed = ed * float(p_expert[e_id].item())
                gf, uf, df = _svd_fuse_collinear_expert_neurons(
                    eg,
                    eu,
                    ed,
                    per_expert_neuron_scores[e_id],
                    target_rank=r_e,
                    cosine_threshold=collinear_cosine,
                )
                g_chunks.append(gf)
                u_chunks.append(uf)
                d_chunks.append(df)

    g_dense = torch.cat(g_chunks, dim=0)
    u_dense = torch.cat(u_chunks, dim=0)
    d_prior = torch.cat(d_chunks, dim=1)

    if g_dense.size(0) < target_inter:
        pad = target_inter - g_dense.size(0)
        g_dense = torch.cat([g_dense, torch.randn(pad, hidden_size) * 0.005], dim=0)
        u_dense = torch.cat([u_dense, torch.randn(pad, hidden_size) * 0.005], dim=0)
        d_prior = torch.cat([d_prior, torch.zeros(hidden_size, pad)], dim=1)

    g_dev = g_dense[:target_inter].to(dev)
    u_dev = u_dense[:target_inter].to(dev)
    d0_dev = d_prior[:, :target_inter].to(dev)

    act_val = _clamped_swiglu_act(x_val, g_dev, u_dev, swiglu_limit)
    y_val_pre = act_val @ d0_dev.T
    val_denom = y_val.norm().clamp_min(1e-8)
    pre_rel_l2 = float(((y_val_pre - y_val).norm() / val_denom).item())
    pre_cos = float(F.cosine_similarity(y_val_pre.flatten(), y_val.flatten(), dim=0).item())

    d_final = d0_dev
    post_rel_l2 = pre_rel_l2
    post_cos = pre_cos
    best_lam_mult = 0.0
    refit_accepted = False

    if ridge_lambda_rel > 0.0:
        act_train = _clamped_swiglu_act(x_train, g_dev, u_dev, swiglu_limit)
        dy_train = y_train - (act_train @ d0_dev.T)
        m_samples, i_dim = act_train.shape
        mult_grid = (0.2, 0.5, 1.0, 2.0, 5.0, 10.0)

        if m_samples <= i_dim:
            k_dual = act_train @ act_train.T
            base_scale = max(float(k_dual.diagonal().mean().item()) * (float(m_samples) / float(i_dim)), 1e-4)
            evals, q_vecs = torch.linalg.eigh(k_dual)
            evals = evals.clamp_min(0.0)
            qt_dy = q_vecs.T @ dy_train
            for mult in mult_grid:
                lam = max(1e-5, float(ridge_lambda_rel) * mult * base_scale)
                alpha = q_vecs @ (qt_dy / (evals.unsqueeze(-1) + lam))
                d_cand = (d0_dev + (alpha.T @ act_train)).contiguous()
                y_val_post = act_val @ d_cand.T
                cand_rel_l2 = float(((y_val_post - y_val).norm() / val_denom).item())
                if cand_rel_l2 < post_rel_l2:
                    d_final = d_cand
                    post_rel_l2 = cand_rel_l2
                    post_cos = float(F.cosine_similarity(y_val_post.flatten(), y_val.flatten(), dim=0).item())
                    best_lam_mult = round(float(ridge_lambda_rel) * mult, 4)
                    refit_accepted = True
        else:
            gram = act_train.T @ act_train
            base_scale = max(float(gram.diagonal().mean().item()), 1e-4)
            evals, q_vecs = torch.linalg.eigh(gram)
            evals = evals.clamp_min(0.0)
            qt_rhs = q_vecs.T @ (act_train.T @ dy_train)
            for mult in mult_grid:
                lam = max(1e-5, float(ridge_lambda_rel) * mult * base_scale)
                delta_d_t = q_vecs @ (qt_rhs / (evals.unsqueeze(-1) + lam))
                d_cand = (d0_dev + delta_d_t.T).contiguous()
                y_val_post = act_val @ d_cand.T
                cand_rel_l2 = float(((y_val_post - y_val).norm() / val_denom).item())
                if cand_rel_l2 < post_rel_l2:
                    d_final = d_cand
                    post_rel_l2 = cand_rel_l2
                    post_cos = float(F.cosine_similarity(y_val_post.flatten(), y_val.flatten(), dim=0).item())
                    best_lam_mult = round(float(ridge_lambda_rel) * mult, 4)
                    refit_accepted = True

    orig_dtype = dense_mlp.w1.weight.dtype
    orig_dev = dense_mlp.w1.weight.device
    dense_mlp.w1.weight.copy_(g_dev.to(device=orig_dev, dtype=orig_dtype))
    dense_mlp.w3.weight.copy_(u_dev.to(device=orig_dev, dtype=orig_dtype))
    dense_mlp.w2.weight.copy_(d_final.to(device=orig_dev, dtype=orig_dtype))

    cap_list = [
        int(per_expert_neuron_scores[e_id].numel()) if e_id in per_expert_neuron_scores else 0
        for e_id in range(num_routed_experts)
    ]
    experts_zero = (
        _allocate_expert_ranks_hamilton(expert_energies, max(0, routed_budget), caps=cap_list).count(0)
        if method == "svd_hybrid"
        else 0
    )
    return {
        "layer_idx": int(layer_idx),
        "method": method,
        "shared_channels_preserved": int(used_channels),
        "routed_channels_distilled": int(max(0, routed_budget)),
        "active_experts_allocated": int(num_routed_experts - experts_zero) if method == "svd_hybrid" else None,
        "val_rel_l2_before_refit": round(pre_rel_l2, 5),
        "val_rel_l2_after_refit": round(post_rel_l2, 5),
        "val_cosine_before_refit": round(pre_cos, 5),
        "val_cosine_after_refit": round(post_cos, 5),
        "selected_ridge_lambda_rel": best_lam_mult if refit_accepted else None,
        "cholesky_refit_accepted": refit_accepted,
    }


@torch.no_grad()
def warmstart_markov_head_from_sidecar(
    target_head: nn.Module | None,
    moe_sd: dict[str, torch.Tensor],
) -> dict[str, Any]:
    if target_head is None:
        return {"markov_transferred": False}

    w1_key = next(
        (
            k
            for k in (
                "markov_head.markov_w1.weight",
                "markov_head.embed.weight",
                "markov_head.w1.weight",
            )
            if k in moe_sd
        ),
        None,
    )
    w2_key = next(
        (
            k
            for k in (
                "markov_head.markov_w2.weight",
                "markov_head.head.weight",
                "markov_head.w2.weight",
            )
            if k in moe_sd
        ),
        None,
    )
    if w1_key is None or w2_key is None:
        return {"markov_transferred": False, "reason": "missing_source_markov_weights"}

    w1 = moe_sd[w1_key]
    w2 = moe_sd[w2_key]
    assert isinstance(target_head, VanillaMarkov)
    target_head.markov_w1.weight.copy_(w1.to(device=target_head.markov_w1.weight.device, dtype=target_head.markov_w1.weight.dtype))
    target_head.markov_w2.weight.copy_(w2.to(device=target_head.markov_w2.weight.device, dtype=target_head.markov_w2.weight.dtype))

    info: dict[str, Any] = {
        "markov_transferred": True,
        "target_head_type": getattr(target_head, "markov_head_type", "vanilla"),
    }

    if isinstance(target_head, GatedMarkovHead) and "markov_head.gate_proj.weight" not in moe_sd:
        nn.init.zeros_(target_head.gate_proj.weight)
        nn.init.constant_(target_head.gate_proj.bias, 2.2)
        info["gated_init"] = "near_identity_bias_2.2"

    elif isinstance(target_head, RNNHead) and "markov_head.joint_proj.weight" not in moe_sd:
        r = int(target_head.markov_rank)
        sample_rows = w1[: min(8192, w1.size(0))].float()
        best_gamma = 1.0
        best_err = float("inf")
        for g_int in range(80, 221, 5):
            g = g_int / 100.0
            err = float((torch.tanh(g * sample_rows) - sample_rows).pow(2).mean().item())
            if err < best_err:
                best_err = err
                best_gamma = g

        jp_w = torch.zeros_like(target_head.joint_proj.weight, dtype=torch.float32)
        jp_b = torch.zeros_like(target_head.joint_proj.bias, dtype=torch.float32)
        eye_r = torch.eye(r, dtype=torch.float32, device=jp_w.device)

        gen = torch.Generator(device="cpu").manual_seed(20261214)
        small_s = (torch.randn((r, r), generator=gen, dtype=torch.float32) * 1e-3).to(jp_w.device)
        small_h = (torch.randn((r, target_head.hidden_size), generator=gen, dtype=torch.float32) * 1e-3).to(jp_w.device)
        jp_w[r : 2 * r, 0:r] = small_s
        jp_w[r : 2 * r, r : 2 * r] = eye_r
        jp_w[r : 2 * r, 2 * r :] = small_h
        jp_w[2 * r : 3 * r, r : 2 * r] = best_gamma * eye_r

        target_head.joint_proj.weight.copy_(jp_w.to(target_head.joint_proj.weight.dtype))
        target_head.joint_proj.bias.copy_(jp_b.to(target_head.joint_proj.bias.dtype))
        info["rnn_optimal_tanh_gain"] = round(best_gamma, 3)
        info["rnn_tanh_mse"] = round(best_err, 7)

    elif isinstance(target_head, RNNHead) and "markov_head.joint_proj.weight" in moe_sd:
        target_head.joint_proj.weight.copy_(
            moe_sd["markov_head.joint_proj.weight"].to(
                device=target_head.joint_proj.weight.device,
                dtype=target_head.joint_proj.weight.dtype,
            )
        )
        target_head.joint_proj.bias.copy_(
            moe_sd["markov_head.joint_proj.bias"].to(
                device=target_head.joint_proj.bias.device,
                dtype=target_head.joint_proj.bias.dtype,
            )
        )
    return info


@torch.no_grad()
def distill_moe_sidecar_into_dense_model(
    dense_model: DeepSeekV41DSparkModel,
    moe_sidecar_path: str,
    *,
    method: str = "svd_hybrid",
    calib_hidden_per_layer: dict[int, torch.Tensor] | None = None,
    num_calib_samples: int = 4096,
    num_val_samples: int = 1024,
    ridge_lambda_rel: float = 0.05,
    collinear_cosine: float = 0.85,
    device: torch.device | str | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    if dense_model.config.ffn_type != "dense":
        raise ValueError(
            f"distill_moe_sidecar_into_dense_model expects dense target (`ffn_type='dense'`), got {dense_model.config.ffn_type!r}"
        )

    moe_sd = _load_sidecar_tensors(moe_sidecar_path)
    src_cfg_path = pathlib.Path(moe_sidecar_path) / "config.json" if os.path.isdir(moe_sidecar_path) else None
    src_cfg = json.loads(src_cfg_path.read_text(encoding="utf-8")) if src_cfg_path and src_cfg_path.exists() else {}

    num_routed = int(src_cfg.get("num_routed_experts", dense_model.config.num_routed_experts))
    top_k = int(src_cfg.get("num_experts_per_tok", dense_model.config.num_experts_per_tok))
    routed_scale = float(src_cfg.get("routed_scaling_factor", dense_model.config.routed_scaling_factor))
    scoring_func = str(src_cfg.get("router_scoring_func", dense_model.config.router_scoring_func))
    swiglu_lim = float(src_cfg.get("swiglu_limit", dense_model.config.swiglu_limit))

    copied_exact: list[str] = []
    target_sd = dict(dense_model.named_parameters())
    target_sd.update(dict(dense_model.named_buffers()))
    for key, dst_tensor in target_sd.items():
        if (
            key.startswith(("embed_tokens.", "lm_head.", "rotary_emb.", "markov_head."))
            or ".ffn." in key
            or ".mlp." in key
        ):
            continue
        if key in moe_sd and tuple(moe_sd[key].shape) == tuple(dst_tensor.shape):
            dst_tensor.copy_(moe_sd[key].to(device=dst_tensor.device, dtype=dst_tensor.dtype))
            copied_exact.append(key)

    markov_report = warmstart_markov_head_from_sidecar(dense_model.markov_head, moe_sd)

    work_dev = (
        torch.device(device)
        if device is not None
        else (torch.device("cuda:0") if torch.cuda.is_available() else dense_model.main_proj.weight.device)
    )
    layer_reports: list[dict[str, Any]] = []
    for l_idx, layer in enumerate(dense_model.layers):
        assert isinstance(layer.ffn, DeepSeekSwiGLUMLP)
        calib_x = calib_hidden_per_layer.get(l_idx) if calib_hidden_per_layer else None
        rep = distill_moe_layer_to_dense_swiglu(
            layer_idx=l_idx,
            moe_sd=moe_sd,
            dense_mlp=layer.ffn,
            post_attn_ln_weight=layer.ffn_norm.weight,
            num_routed_experts=num_routed,
            top_k=top_k,
            routed_scaling_factor=routed_scale,
            router_scoring_func=scoring_func,
            swiglu_limit=swiglu_lim,
            method=method,
            calib_inputs=calib_x,
            num_calib_samples=num_calib_samples,
            num_val_samples=num_val_samples,
            ridge_lambda_rel=ridge_lambda_rel,
            collinear_cosine=collinear_cosine,
            device=work_dev,
            seed=seed,
        )
        layer_reports.append(rep)

    return {
        "source_moe_sidecar": str(moe_sidecar_path),
        "target_ffn_type": "dense",
        "target_intermediate_size": int(dense_model.config.intermediate_size),
        "exact_trunk_tensors_copied": len(copied_exact),
        "markov_warmstart": markov_report,
        "layers": layer_reports,
    }


__all__ = [
    "distill_moe_layer_to_dense_swiglu",
    "distill_moe_sidecar_into_dense_model",
    "warmstart_markov_head_from_sidecar",
]
