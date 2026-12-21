"""Exact DeepSeek-V4.1-Flash-1214 Bundled `mtp.0..2` (`512`-Row KV ABI) DSpark Draft Model."""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F
from transformers import PreTrainedModel
from transformers.cache_utils import Cache

from deepspec.modeling.dspark.common import (
    AcceptRatePredictor,
    DSparkForwardOutput,
    build_eval_mask,
    create_noise_embed,
    create_position_ids,
    log_sampler_stats,
    sample_anchor_positions,
)
from deepspec.modeling.dspark.markov_head import build_markov_head
from deepspec.utils.sampling import sample_tokens
from .config import DeepSeekV41DSparkConfig


class DeepSeekRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-20) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return ((xf * rstd).to(orig_dtype)) * self.weight


class SingleLinearAcceptPredictor(nn.Module):
    """Exact `mtp.confidence_head.proj` (`[1, 5376]` bias-free linear dot product on `[x_k | markov_emb]`)."""

    def __init__(self, input_dim: int = 5376) -> None:
        super().__init__()
        self.proj = nn.Linear(int(input_dim), 1, bias=False)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.proj(features)


class InterleavedRotaryEmbedding(nn.Module):
    """
    `DeepSeek-V4.1-Flash` window-layer RoPE (`theta = 10000.0`, no YaRN on window-only draft layers `mtp.0..2`),
    computed in FP32 over adjacent pairs `(2i, 2i+1)` on the trailing `qk_rope_head_dim` (`64`) slice.
    """

    def __init__(self, rope_dim: int = 64, theta: float = 10000.0) -> None:
        super().__init__()
        self.rope_dim = int(rope_dim)
        inv_freq = 1.0 / (
            float(theta) ** (torch.arange(0, self.rope_dim, 2, dtype=torch.float64) / float(self.rope_dim))
        ).float()
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.LongTensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Returns FP32 `(cos, sin)` of shape `[B, S, rope_dim // 2]`
        freqs = torch.einsum("bs,d->bsd", position_ids.float(), self.inv_freq.to(position_ids.device))
        return freqs.cos(), freqs.sin()


def apply_tail_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    rope_dim: int = 64,
    interleaved: bool = True,
    inverse: bool = False,
) -> torch.Tensor:
    """
    Rotate ONLY the trailing `rope_dim` (`64`) elements of `x` (`[..., 512]`) in FP32 with a single
    rounding back to `x.dtype`, supporting both forward rotation (`q`, `kv`) and inverse rotation
    (`rope^-1` on attention output `o[..., -64:]` before `wo_a`).
    """
    if rope_dim <= 0:
        return x
    orig_dtype = x.dtype
    nope_part = x[..., :-rope_dim]
    tail = x[..., -rope_dim:].float()

    # Broadcast cos/sin (`[B, S, D/2]`) across any head dimension (`[B, H, S, D/2]` or `[B, S, H, D/2]`)
    if x.ndim == 4 and cos.ndim == 3:
        if x.size(1) == cos.size(1):
            # `[B, S, H, D]`
            c = cos.unsqueeze(2)
            s = sin.unsqueeze(2)
        else:
            # `[B, H, S, D]`
            c = cos.unsqueeze(1)
            s = sin.unsqueeze(1)
    else:
        c, s = cos, sin

    if inverse:
        s = -s

    if interleaved:
        xe = tail[..., 0::2]
        xo = tail[..., 1::2]
        out_e = xe * c - xo * s
        out_o = xo * c + xe * s
        rot_tail = torch.stack((out_e, out_o), dim=-1).flatten(-2)
    else:
        half = rope_dim // 2
        x1, x2 = tail[..., :half], tail[..., half:]
        rot_tail = torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1)

    return torch.cat((nope_part, rot_tail.to(orig_dtype)), dim=-1)


class DeepSeekV41SinglePassMHC(nn.Module):
    """
    Exact 4-stream single-pass Sinkhorn-20 manifold-constrained Hyper-Connection (`inference/model.py`):
      - `fn`: `F32 [24, 4 * hidden_size]` (`[24, 20480]`)
      - `base`: `F32 [24]`
      - `scale`: `F32 [3]`
    Each sublayer collapses `x` (`[B, S, 4, H]`) using the *previous* sublayer's `pre_mix`, predicts
    `(pre_new, post, comb)` from `x`, runs 20 Sinkhorn projections on `comb` (`4x4` doubly-stochastic),
    updates `x` in FP32 with one BF16 rounding, and hands `pre_new` forward.
    """

    def __init__(self, config: DeepSeekV41DSparkConfig) -> None:
        super().__init__()
        self.hc_mult = int(config.hc_mult)
        self.hidden_size = int(config.hidden_size)
        self.sinkhorn_iters = int(config.hc_sinkhorn_iters)
        self.hc_eps = float(config.hc_eps)
        self.norm_eps = float(config.rms_norm_eps)

        flat_dim = self.hc_mult * self.hidden_size
        out_dim = 2 * self.hc_mult + self.hc_mult * self.hc_mult  # 4 + 4 + 16 = 24
        self.fn = nn.Parameter(torch.zeros((out_dim, flat_dim), dtype=torch.float32))
        self.base = nn.Parameter(torch.zeros((out_dim,), dtype=torch.float32))
        self.scale = nn.Parameter(torch.ones((3,), dtype=torch.float32))

        with torch.no_grad():
            # Identity-regime initialization: uniform pre/post, diagonal-dominant Birkhoff comb
            self.base[0 : self.hc_mult].fill_(0.0)
            self.base[self.hc_mult : 2 * self.hc_mult].fill_(-1.386294)  # 2 * sigmoid(-1.386) ~ 0.4
            eye_flat = (torch.eye(self.hc_mult, dtype=torch.float32) * 3.0).reshape(-1)
            self.base[2 * self.hc_mult :].copy_(eye_flat)

    def compute_mixes(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m = self.hc_mult
        flat = x.flatten(-2).float()
        rstd = torch.rsqrt(flat.pow(2).mean(dim=-1, keepdim=True) + self.norm_eps)
        mixes = F.linear(flat, self.fn.float()) * rstd

        pre = torch.sigmoid(mixes[..., 0:m] * self.scale[0].float() + self.base[0:m].float()) + self.hc_eps
        post = 2.0 * torch.sigmoid(
            mixes[..., m : 2 * m] * self.scale[1].float() + self.base[m : 2 * m].float()
        )
        comb_logits = (
            mixes[..., 2 * m :].unflatten(-1, (m, m)) * self.scale[2].float()
            + self.base[2 * m :].float().view(m, m)
        )
        comb = torch.softmax(comb_logits, dim=-1) + self.hc_eps

        # Sinkhorn-20: 1 column pass + (sinkhorn_iters - 1) row+column passes
        comb = comb / (comb.sum(dim=-2, keepdim=True) + self.hc_eps)
        for _ in range(max(0, self.sinkhorn_iters - 1)):
            comb = comb / (comb.sum(dim=-1, keepdim=True) + self.hc_eps)
            comb = comb / (comb.sum(dim=-2, keepdim=True) + self.hc_eps)
        return pre, post, comb

    @staticmethod
    def collapse(x: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
        return (x.float() * pre_mix.float().unsqueeze(-1)).sum(dim=-2).to(x.dtype)

    @staticmethod
    def update_streams(
        x: torch.Tensor,
        sublayer_out: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
    ) -> torch.Tensor:
        # `x'[i] = post[i] * y + sum_j comb[j, i] * x[j]`, FP32 accumulation + single BF16 rounding
        mixed_x = torch.einsum("...ji,...jd->...id", comb.float(), x.float())
        updated = post.float().unsqueeze(-1) * sublayer_out.float().unsqueeze(-2) + mixed_x
        return updated.to(x.dtype)


def create_dsv41_dspark_block_mask(*args, **kwargs):
    """Compatibility helper retained for external callers; local SWA-128 window gather is used directly."""
    del args, kwargs
    return None


class DeepSeekV41MLASWAAttention(nn.Module):
    """
    Exact `DeepSeek-V4.1-Flash-1214` `mtp.{0..2}.attn` (`512`-Row KV Latent + In-Place RoPE + `rope^-1`):
      - `wq_a`: `[1280, 5120]`, `q_norm`: `[1280]`, `wq_b`: `[32768, 1280]` (`64 heads x 512`)
      - `wkv`:  `[512, 5120]` (**512 rows**, NOT 576!), `kv_norm`: `[512]` -> `K == V` (`512`-wide)
      - In-place interleaved RoPE (`theta=10000`) on `q[..., -64:]` and `kv[..., -64:]`
      - Learnable per-head `attn_sink: F32 [64]` in softmax denominator, scale `512^-0.5`
      - Post-attention inverse RoPE (`rope^-1`) on `o[..., -64:]` before `wo_a`
      - `wo_a`: `[8192, 4096]` (`8` head-groups of `[1024, 8*512]`), `wo_b`: `[5120, 8192]`
    """

    def __init__(self, config: DeepSeekV41DSparkConfig, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = int(layer_idx)
        self.hidden_size = int(config.hidden_size)
        self.num_heads = int(config.num_attention_heads)
        self.kv_latent_dim = int(config.kv_latent_dim)
        self.rope_dim = int(config.qk_rope_head_dim)
        self.rope_in_place = bool(config.rope_in_place)
        self.rope_interleaved = bool(config.rope_interleaved)
        self.use_attn_sink = bool(config.use_attn_sink)
        self.q_lora_rank = int(config.q_lora_rank)
        self.o_num_groups = int(config.o_num_groups)
        self.o_rank_per_group = int(config.o_lora_rank_per_group)
        self.o_total_rank = self.o_num_groups * self.o_rank_per_group
        self.sliding_window = int(config.sliding_window)

        self.head_dim = self.kv_latent_dim if self.rope_in_place else (self.kv_latent_dim + self.rope_dim)
        self.scaling = self.head_dim**-0.5

        if self.num_heads % self.o_num_groups != 0:
            raise ValueError(f"o_num_groups ({self.o_num_groups}) must divide num_heads ({self.num_heads})")

        self.wq_a = nn.Linear(self.hidden_size, self.q_lora_rank, bias=False)
        self.q_norm = DeepSeekRMSNorm(self.q_lora_rank, eps=config.rms_norm_eps)
        self.wq_b = nn.Linear(self.q_lora_rank, self.num_heads * self.head_dim, bias=False)

        # Exact 512-row `wkv` when `rope_in_place=True` (`[512, 5120]`)
        self.wkv = nn.Linear(self.hidden_size, self.head_dim, bias=False)
        self.kv_norm = DeepSeekRMSNorm(self.kv_latent_dim, eps=config.rms_norm_eps)

        if self.use_attn_sink:
            self.attn_sink = nn.Parameter(torch.zeros((self.num_heads,), dtype=torch.float32))
        else:
            self.register_parameter("attn_sink", None)

        # Stored in 1214 safetensors as `[8192, 4096]` (`8` groups of `[1024, 8 * 512]`)
        heads_per_grp = self.num_heads // self.o_num_groups
        self.wo_a = nn.Linear(heads_per_grp * self.kv_latent_dim, self.o_total_rank, bias=False)
        self.wo_b = nn.Linear(self.o_total_rank, self.hidden_size, bias=False)

    def _project_and_rotate_kv(
        self,
        states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        raw = self.wkv(states)
        if self.rope_in_place:
            normed = self.kv_norm(raw)
            return apply_tail_rope(
                normed,
                cos,
                sin,
                rope_dim=self.rope_dim,
                interleaved=self.rope_interleaved,
                inverse=False,
            )
        c_kv, k_rope = raw.split([self.kv_latent_dim, self.rope_dim], dim=-1)
        c_kv = self.kv_norm(c_kv)
        full = torch.cat([c_kv, k_rope], dim=-1)
        return apply_tail_rope(full, cos, sin, rope_dim=self.rope_dim, interleaved=self.rope_interleaved)

    def _softmax_with_sink(
        self,
        scores: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute exact `softmax_j(scores_j, +attn_sink_h)` in FP32:
          `probs_j = exp(scores_j - m) / (exp(sink_h - m) + sum_{k in valid} exp(scores_k - m))`
        where `scores` has shape `[..., H, Q_b, K_loc]` and `valid_mask` is boolean broadcastable.
        """
        sf = scores.float().masked_fill(~valid_mask, float("-inf"))
        has_any = valid_mask.any(dim=-1, keepdim=True)
        if self.attn_sink is not None:
            sink_shape = [1] * (sf.ndim - 3) + [self.num_heads, 1, 1]
            sink = self.attn_sink.float().view(*sink_shape).expand_as(sf[..., :1])
            m = torch.maximum(sf.amax(dim=-1, keepdim=True), sink)
            m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
            exp_s = torch.where(valid_mask, torch.exp(sf - m), torch.zeros_like(sf))
            denom = torch.exp(sink - m) + exp_s.sum(dim=-1, keepdim=True)
            probs = exp_s / denom.clamp_min(1e-20)
        else:
            sf_safe = torch.where(has_any, sf, torch.zeros_like(sf))
            probs = torch.softmax(sf_safe, dim=-1)
            probs = torch.where(valid_mask, probs, torch.zeros_like(probs))
        return probs

    def _apply_grouped_wo(self, attn_out_bshd: torch.Tensor) -> torch.Tensor:
        # `attn_out_bshd`: `[B, Q, H, kv_latent_dim]` -> group into `[B, Q, G, (H/G)*512]`
        bsz, q_len, _, _ = attn_out_bshd.shape
        grp_in = self.wo_a.in_features
        grouped = attn_out_bshd.reshape(bsz, q_len, self.o_num_groups, grp_in)
        wo_a_weight = self.wo_a.weight
        wo_a_3d = wo_a_weight.view(self.o_num_groups, self.o_rank_per_group, grp_in)
        o_low = torch.einsum("bqgi,goi->bqgo", grouped, wo_a_3d).reshape(bsz, q_len, self.o_total_rank)
        return self.wo_b(o_low)

    def forward_packed_blocks(
        self,
        *,
        hidden_states: torch.Tensor,
        target_hidden_states: torch.Tensor,
        ctx_cos_sin: tuple[torch.Tensor, torch.Tensor],
        dft_cos_sin: tuple[torch.Tensor, torch.Tensor],
        anchor_positions: torch.Tensor,
        block_keep_mask: torch.Tensor,
        block_size: int,
    ) -> torch.Tensor:
        """
        Fast, exact local-window SWA-128 + bidirectional block-`block_size` training pass across all
        `num_anchors` (`512`) blocks without `8192 x 8192` full-sequence materialization:
          - Each block gathers only its `[anchor - W .. anchor - 1]` (`W = 128`) context latent rows
            plus its own `block_size` (`5` or `8`) draft latent rows (`133` or `136` total keys/block!).
          - Applies exact `attn_sink[64]` softmax denominator and `rope^-1` output un-rotation.
        """
        bsz, q_total, _ = hidden_states.shape
        seq_len = target_hidden_states.size(1)
        num_blocks = anchor_positions.size(1)
        win = int(self.sliding_window)

        q_raw = self.wq_b(self.q_norm(self.wq_a(hidden_states))).view(bsz, q_total, self.num_heads, self.head_dim)
        q_rot = apply_tail_rope(
            q_raw,
            dft_cos_sin[0],
            dft_cos_sin[1],
            rope_dim=self.rope_dim,
            interleaved=self.rope_interleaved,
            inverse=False,
        )  # `[B, N_b * B_blk, H, 512]`

        kv_ctx = self._project_and_rotate_kv(target_hidden_states, ctx_cos_sin[0], ctx_cos_sin[1])  # `[B, S, 512]`
        kv_dft = self._project_and_rotate_kv(hidden_states, dft_cos_sin[0], dft_cos_sin[1])         # `[B, Q, 512]`

        # Gather local `win` (`128`) context rows preceding each `anchor_pos` (`[anchor - win .. anchor - 1]`)
        offsets = torch.arange(-win, 0, device=hidden_states.device).view(1, 1, win)
        ctx_idx = anchor_positions.unsqueeze(-1) + offsets  # `[B, N_b, W]`
        ctx_valid = (ctx_idx >= 0) & (ctx_idx < seq_len) & block_keep_mask.unsqueeze(-1)
        safe_ctx_idx = ctx_idx.clamp(0, max(0, seq_len - 1)).reshape(bsz, num_blocks * win)
        gathered_ctx = torch.gather(
            kv_ctx,
            1,
            safe_ctx_idx.unsqueeze(-1).expand(-1, -1, self.head_dim),
        ).view(bsz, num_blocks, win, self.head_dim)

        dft_blocks = kv_dft.view(bsz, num_blocks, block_size, self.head_dim)
        kv_local = torch.cat([gathered_ctx, dft_blocks], dim=2)  # `[B, N_b, W + B_blk, 512]`

        dft_valid = block_keep_mask.unsqueeze(-1).expand(bsz, num_blocks, block_size)
        local_valid = torch.cat([ctx_valid, dft_valid], dim=2)   # `[B, N_b, W + B_blk]`

        # `[B, N_b, H, B_blk, 512]` @ `[B, N_b, 1, 512, W + B_blk]` -> `[B, N_b, H, B_blk, W + B_blk]`
        q_blk = q_rot.view(bsz, num_blocks, block_size, self.num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        scores = torch.matmul(q_blk, kv_local.unsqueeze(2).transpose(-1, -2)) * self.scaling
        probs = self._softmax_with_sink(scores, local_valid[:, :, None, None, :]).to(kv_local.dtype)

        # Since `K == V` in 1214 (`512`-dim shared latent), weighted sum over `kv_local` gives `o`
        attn_out = torch.matmul(probs, kv_local.unsqueeze(2))  # `[B, N_b, H, B_blk, 512]`
        attn_out = attn_out[..., : self.kv_latent_dim].permute(0, 1, 3, 2, 4).reshape(
            bsz, q_total, self.num_heads, self.kv_latent_dim
        )

        if self.rope_in_place:
            attn_out = apply_tail_rope(
                attn_out,
                dft_cos_sin[0],
                dft_cos_sin[1],
                rope_dim=self.rope_dim,
                interleaved=self.rope_interleaved,
                inverse=True,
            )

        return self._apply_grouped_wo(attn_out)

    def forward_incremental(
        self,
        *,
        hidden_states: torch.Tensor,
        target_hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        past_key_values: Optional[Cache] = None,
    ) -> torch.Tensor:
        """Single-block incremental evaluation pass (`DynamicCache` + SWA-128 + bidirectional draft block)."""
        bsz, q_len, _ = hidden_states.shape
        ctx_len = target_hidden_states.size(1)
        cos_all, sin_all = position_embeddings
        cos_ctx, cos_dft = cos_all[:, :ctx_len], cos_all[:, ctx_len : ctx_len + q_len]
        sin_ctx, sin_dft = sin_all[:, :ctx_len], sin_all[:, ctx_len : ctx_len + q_len]

        q_raw = self.wq_b(self.q_norm(self.wq_a(hidden_states))).view(bsz, q_len, self.num_heads, self.head_dim)
        q_rot = apply_tail_rope(
            q_raw,
            cos_dft,
            sin_dft,
            rope_dim=self.rope_dim,
            interleaved=self.rope_interleaved,
            inverse=False,
        ).transpose(1, 2)  # `[B, H, q_len, 512]`

        kv_ctx = self._project_and_rotate_kv(target_hidden_states, cos_ctx, sin_ctx)
        kv_dft = self._project_and_rotate_kv(hidden_states, cos_dft, sin_dft)
        kv_step = torch.cat([kv_ctx, kv_dft], dim=1).unsqueeze(1)  # `[B, 1, ctx + q, 512]`

        if past_key_values is not None:
            k_full, _ = past_key_values.update(kv_step, kv_step, self.layer_idx)
        else:
            k_full = kv_step

        kv_len = k_full.size(-2)
        dft_start = kv_len - q_len
        win_start = max(0, dft_start - self.sliding_window) if self.sliding_window > 0 else 0
        k_win = k_full[:, :, win_start:, :]  # `[B, 1, <= 128 + q_len, 512]`

        scores = torch.matmul(q_rot, k_win.transpose(-1, -2)) * self.scaling
        valid = torch.ones((1, 1, 1, k_win.size(-2)), dtype=torch.bool, device=scores.device)
        probs = self._softmax_with_sink(scores, valid).to(k_win.dtype)
        attn_out = torch.matmul(probs, k_win)[..., : self.kv_latent_dim].transpose(1, 2).contiguous()

        if self.rope_in_place:
            attn_out = apply_tail_rope(
                attn_out,
                cos_dft,
                sin_dft,
                rope_dim=self.rope_dim,
                interleaved=self.rope_interleaved,
                inverse=True,
            )
        return self._apply_grouped_wo(attn_out)


class DeepSeekSwiGLUMLP(nn.Module):
    """
    Clamped SwiGLU FFN supporting both native `mtp.*` naming (`w1`, `w3`, `w2` with `swiglu_limit=10`)
    and `gate_proj` / `up_proj` / `down_proj` property aliases for distillation & quantizer compatibility.
    """

    def __init__(self, hidden_size: int, intermediate_size: int, swiglu_limit: float = 10.0) -> None:
        super().__init__()
        self.swiglu_limit = float(swiglu_limit)
        self.w1 = nn.Linear(hidden_size, intermediate_size, bias=False)  # gate
        self.w3 = nn.Linear(hidden_size, intermediate_size, bias=False)  # up
        self.w2 = nn.Linear(intermediate_size, hidden_size, bias=False)  # down

    @property
    def gate_proj(self) -> nn.Linear:
        return self.w1

    @property
    def up_proj(self) -> nn.Linear:
        return self.w3

    @property
    def down_proj(self) -> nn.Linear:
        return self.w2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        g = self.w1(x).float()
        u = self.w3(x).float()
        if self.swiglu_limit > 0.0:
            g = g.clamp(max=self.swiglu_limit)
            u = u.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
        act = (F.silu(g) * u).to(orig_dtype)
        return self.w2(act)


class DeepSeekV41MoERouterGate(nn.Module):
    """Matches `mtp.{0..2}.ffn.gate.{weight, bias, bias_vl}` exact parameter ownership."""

    def __init__(self, hidden_size: int, num_experts: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty((num_experts, hidden_size)))
        self.register_buffer("bias", torch.zeros((num_experts,), dtype=torch.float32))
        self.register_buffer("bias_vl", torch.zeros((num_experts,), dtype=torch.float32))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)


class DeepSeekV41MoEFFN(nn.Module):
    """
    Exact `DeepSeek-V4.1-Flash-1214` `mtp.{0..2}.ffn` (`128` routed experts top-3 + `1` shared expert):
      - `scores = sqrt(softplus(fp32(u) @ fp32(gate.weight)^T))` (or `sigmoid` legacy option)
      - `topk(scores + gate.bias, k=3)`, normalized `(scores_topk / (sum + 1e-20)) * 1.5`
      - Clamped SwiGLU (`swiglu_limit = 10.0`) on routed and shared experts.
    """

    def __init__(self, config: DeepSeekV41DSparkConfig) -> None:
        super().__init__()
        self.hidden_size = int(config.hidden_size)
        self.num_experts = int(config.num_routed_experts)
        self.top_k = int(config.num_experts_per_tok)
        self.scoring_func = str(config.router_scoring_func).lower()
        self.routed_scale = float(config.routed_scaling_factor)
        self.swiglu_limit = float(config.swiglu_limit)

        self.gate = DeepSeekV41MoERouterGate(self.hidden_size, self.num_experts)
        self.experts = nn.ModuleList(
            [
                DeepSeekSwiGLUMLP(
                    self.hidden_size,
                    int(config.moe_intermediate_size),
                    swiglu_limit=self.swiglu_limit,
                )
                for _ in range(self.num_experts)
            ]
        )
        self.shared_experts = (
            DeepSeekSwiGLUMLP(
                self.hidden_size,
                int(config.moe_intermediate_size) * int(config.num_shared_experts),
                swiglu_limit=self.swiglu_limit,
            )
            if int(config.num_shared_experts) > 0
            else None
        )

    def _compute_scores(self, flat_x: torch.Tensor) -> torch.Tensor:
        logits = F.linear(flat_x.float(), self.gate.weight.float())
        if self.scoring_func == "sqrtsoftplus":
            return torch.sqrt(F.softplus(logits))
        return torch.sigmoid(logits)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        flat_x = x.reshape(-1, self.hidden_size)

        scores = self._compute_scores(flat_x)
        biased_scores = scores + self.gate.bias.float().unsqueeze(0)
        _, topk_idx = torch.topk(biased_scores, k=self.top_k, dim=-1, sorted=False)
        topk_w = scores.gather(-1, topk_idx)
        topk_w = (topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)) * self.routed_scale

        routed_fp32 = torch.zeros((flat_x.size(0), self.hidden_size), device=flat_x.device, dtype=torch.float32)
        for e_id in topk_idx.unique().tolist():
            match = topk_idx == int(e_id)
            tok_mask = match.any(dim=-1)
            tok_w = (topk_w * match.float()).sum(dim=-1, keepdim=True)[tok_mask]
            e_out = self.experts[int(e_id)](flat_x[tok_mask]).float()
            routed_fp32[tok_mask] = routed_fp32[tok_mask] + tok_w * e_out

        out = routed_fp32.to(flat_x.dtype)
        if self.shared_experts is not None:
            out = out + self.shared_experts(flat_x)
        return out.view(orig_shape)


class DeepSeekV41DSparkDecoderLayer(nn.Module):
    def __init__(self, config: DeepSeekV41DSparkConfig, layer_idx: int) -> None:
        super().__init__()
        self.use_mhc = int(config.hc_mult) > 1
        self.attn_norm = DeepSeekRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attn = DeepSeekV41MLASWAAttention(config, layer_idx=layer_idx)
        self.ffn_norm = DeepSeekRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        if self.use_mhc:
            self.hc_attn = DeepSeekV41SinglePassMHC(config)
            self.hc_ffn = DeepSeekV41SinglePassMHC(config)
        else:
            self.hc_attn = None
            self.hc_ffn = None

        if config.ffn_type == "moe":
            self.ffn: nn.Module = DeepSeekV41MoEFFN(config)
        elif config.ffn_type == "dense":
            self.ffn = DeepSeekSwiGLUMLP(
                int(config.hidden_size),
                int(config.intermediate_size),
                swiglu_limit=float(config.swiglu_limit),
            )
        else:
            raise ValueError(f"Unsupported ffn_type: {config.ffn_type!r}")

    @property
    def self_attn(self) -> DeepSeekV41MLASWAAttention:
        return self.attn

    @property
    def mlp(self) -> nn.Module:
        return self.ffn

    @property
    def input_layernorm(self) -> DeepSeekRMSNorm:
        return self.attn_norm

    @property
    def post_attention_layernorm(self) -> DeepSeekRMSNorm:
        return self.ffn_norm

    def forward_packed(
        self,
        *,
        streams: torch.Tensor,
        pre_mix: Optional[torch.Tensor],
        target_hidden_states: torch.Tensor,
        ctx_cos_sin: tuple[torch.Tensor, torch.Tensor],
        dft_cos_sin: tuple[torch.Tensor, torch.Tensor],
        anchor_positions: torch.Tensor,
        block_keep_mask: torch.Tensor,
        block_size: int,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.use_mhc:
            assert self.hc_attn is not None and self.hc_ffn is not None and pre_mix is not None
            pre_a, post_a, comb_a = self.hc_attn.compute_mixes(streams)
            u_attn = self.attn_norm(self.hc_attn.collapse(streams, pre_mix))
            y_attn = self.attn.forward_packed_blocks(
                hidden_states=u_attn,
                target_hidden_states=target_hidden_states,
                ctx_cos_sin=ctx_cos_sin,
                dft_cos_sin=dft_cos_sin,
                anchor_positions=anchor_positions,
                block_keep_mask=block_keep_mask,
                block_size=block_size,
            )
            streams = self.hc_attn.update_streams(streams, y_attn, post_a, comb_a)

            pre_f, post_f, comb_f = self.hc_ffn.compute_mixes(streams)
            u_ffn = self.ffn_norm(self.hc_ffn.collapse(streams, pre_a))
            y_ffn = self.ffn(u_ffn)
            streams = self.hc_ffn.update_streams(streams, y_ffn, post_f, comb_f)
            return streams, pre_f

        y_attn = self.attn.forward_packed_blocks(
            hidden_states=self.attn_norm(streams),
            target_hidden_states=target_hidden_states,
            ctx_cos_sin=ctx_cos_sin,
            dft_cos_sin=dft_cos_sin,
            anchor_positions=anchor_positions,
            block_keep_mask=block_keep_mask,
            block_size=block_size,
        )
        streams = streams + y_attn
        return streams + self.ffn(self.ffn_norm(streams)), None

    def forward_incremental(
        self,
        *,
        streams: torch.Tensor,
        pre_mix: Optional[torch.Tensor],
        target_hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        past_key_value: Optional[Cache] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.use_mhc:
            assert self.hc_attn is not None and self.hc_ffn is not None and pre_mix is not None
            pre_a, post_a, comb_a = self.hc_attn.compute_mixes(streams)
            u_attn = self.attn_norm(self.hc_attn.collapse(streams, pre_mix))
            y_attn = self.attn.forward_incremental(
                hidden_states=u_attn,
                target_hidden_states=target_hidden_states,
                position_embeddings=position_embeddings,
                past_key_values=past_key_value,
            )
            streams = self.hc_attn.update_streams(streams, y_attn, post_a, comb_a)

            pre_f, post_f, comb_f = self.hc_ffn.compute_mixes(streams)
            u_ffn = self.ffn_norm(self.hc_ffn.collapse(streams, pre_a))
            y_ffn = self.ffn(u_ffn)
            streams = self.hc_ffn.update_streams(streams, y_ffn, post_f, comb_f)
            return streams, pre_f

        y_attn = self.attn.forward_incremental(
            hidden_states=self.attn_norm(streams),
            target_hidden_states=target_hidden_states,
            position_embeddings=position_embeddings,
            past_key_values=past_key_value,
        )
        streams = streams + y_attn
        return streams + self.ffn(self.ffn_norm(streams)), None


class DeepSeekV41DSparkModel(PreTrainedModel):
    """
    Exact `DeepSeek-V4.1-Flash-1214` Bundled `mtp.0..2` (`512`-Row KV ABI) DSpark Draft Model:
      - `main_proj` (`[5120, 15360]`) + `main_norm` (`[5120]`) fuses 3 target tap vectors
        (stream-mean of attention inputs at layers `37, 38, 39` = 0-indexed post-layers `[36, 37, 38]`).
      - 3 `mtp` stages with `512`-row `wkv` + in-place interleaved RoPE + `attn_sink[64]` + `rope^-1`
        + `8192`-wide `wo_a/wo_b` + 4-stream single-pass Sinkhorn-20 mHC + `sqrt(softplus)` clamped-SwiGLU MoE.
      - Parameter-free `block_size` (`5` native -> `6` verify rows; `8` extended horizon -> `9` verify rows).
      - `markov_head` (`[129280, 256] x 2`) + `confidence_head` (`SingleLinearAcceptPredictor [1, 5376]`).
    """

    config_class = DeepSeekV41DSparkConfig
    _no_split_modules = ["DeepSeekV41DSparkDecoderLayer"]

    def __init__(self, config: DeepSeekV41DSparkConfig) -> None:
        super().__init__(config)
        self.config = config
        self.target_layer_ids = [int(x) for x in config.target_layer_ids]
        self.block_size = int(config.block_size)
        self.mask_token_id = int(config.mask_token_id)
        self.num_anchors = int(config.num_anchors)
        self.sliding_window = int(config.sliding_window)
        self.hc_mult = int(config.hc_mult)

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.set_embedding_head_trainable(False)

        self.layers = nn.ModuleList(
            [DeepSeekV41DSparkDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.main_proj = nn.Linear(len(self.target_layer_ids) * config.hidden_size, config.hidden_size, bias=False)
        self.main_norm = DeepSeekRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.norm = DeepSeekRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = InterleavedRotaryEmbedding(config.qk_rope_head_dim, theta=config.rope_theta)

        self.markov_head = build_markov_head(config)
        self.enable_confidence_head = bool(config.enable_confidence_head)
        self.confidence_head_with_markov = bool(
            config.enable_confidence_head and config.confidence_head_with_markov and self.markov_head is not None
        )
        self.confidence_head: Optional[nn.Module] = None
        if self.enable_confidence_head:
            in_dim = int(config.hidden_size) + (int(config.markov_rank) if self.confidence_head_with_markov else 0)
            if str(config.confidence_head_type).lower() == "linear":
                self.confidence_head = SingleLinearAcceptPredictor(input_dim=in_dim)
            else:
                self.confidence_head = AcceptRatePredictor(input_dim=in_dim)

        self.post_init()

    @property
    def fc(self) -> nn.Linear:
        return self.main_proj

    @property
    def hidden_norm(self) -> DeepSeekRMSNorm:
        return self.main_norm

    def _init_weights(self, module: nn.Module) -> None:
        std = float(self.config.initializer_range)
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)

    def initialize_embeddings_and_head(
        self,
        *,
        embed_tokens: nn.Module | torch.Tensor,
        lm_head: nn.Module | torch.Tensor,
        freeze: bool = True,
    ) -> None:
        emb_w = embed_tokens.weight if isinstance(embed_tokens, nn.Module) else embed_tokens
        head_w = lm_head.weight if isinstance(lm_head, nn.Module) else lm_head
        with torch.no_grad():
            self.embed_tokens.weight.copy_(emb_w.detach().to(self.embed_tokens.weight.dtype))
            self.lm_head.weight.copy_(head_w.detach().to(self.lm_head.weight.dtype))
        if freeze:
            self.set_embedding_head_trainable(False)

    def set_embedding_head_trainable(self, trainable: bool) -> None:
        self.embed_tokens.requires_grad_(trainable)
        self.lm_head.requires_grad_(trainable)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_states)

    def predict_confidence_step(
        self,
        hidden_states: torch.Tensor,
        prev_token_ids: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        if self.confidence_head is None:
            return None
        if self.confidence_head_with_markov:
            assert self.markov_head is not None and prev_token_ids is not None
            prev_emb = self.markov_head.get_prev_embeddings(prev_token_ids).to(hidden_states.dtype)
            return self.confidence_head(torch.cat([hidden_states, prev_emb], dim=-1)).float()
        return self.confidence_head(hidden_states).float()

    def sample_draft_tokens(
        self,
        base_logits: torch.Tensor,
        *,
        first_prev_token_ids: torch.Tensor,
        temperature: float = 0.0,
        hidden_states: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, prop_len = base_logits.shape[:2]
        if prop_len == 0:
            return torch.empty(bsz, 0, dtype=torch.long, device=base_logits.device), base_logits
        if self.markov_head is None:
            return sample_tokens(base_logits, temperature), base_logits
        return self.markov_head.sample_block_tokens(
            base_logits,
            first_prev_token_ids=first_prev_token_ids,
            hidden_states=hidden_states,
            temperature=temperature,
        )

    def _init_streams_and_pre_mix(self, noise_embedding: torch.Tensor) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.hc_mult <= 1:
            return noise_embedding, None
        bsz, q_len, h_dim = noise_embedding.shape
        streams = noise_embedding.unsqueeze(-2).expand(bsz, q_len, self.hc_mult, h_dim).contiguous()
        # Exact `inference/model.py` initial one-hot collapse `[1, 0, 0, 0]`
        pre_mix = torch.zeros((bsz, q_len, self.hc_mult), device=noise_embedding.device, dtype=torch.float32)
        pre_mix[..., 0] = 1.0
        return streams, pre_mix

    def _finalize_streams(self, streams: torch.Tensor, pre_mix: Optional[torch.Tensor]) -> torch.Tensor:
        if self.hc_mult > 1 and pre_mix is not None:
            collapsed = DeepSeekV41SinglePassMHC.collapse(streams, pre_mix)
            return self.norm(collapsed)
        return self.norm(streams)

    def _forward_backbone(
        self,
        *,
        position_ids: torch.LongTensor,
        noise_embedding: torch.Tensor,
        target_hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[Cache] = None,
        use_cache: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        """Incremental evaluation forward compatible with `deepspec.eval.dspark.draft_ops.forward_dspark_draft_block`."""
        del attention_mask, use_cache, kwargs
        main_x = self.main_norm(self.main_proj(target_hidden_states))
        pos_emb = self.rotary_emb(position_ids)
        streams, pre_mix = self._init_streams_and_pre_mix(noise_embedding)
        for layer in self.layers:
            streams, pre_mix = layer.forward_incremental(
                streams=streams,
                pre_mix=pre_mix,
                target_hidden_states=main_x,
                position_embeddings=pos_emb,
                past_key_value=past_key_values,
            )
        return self._finalize_streams(streams, pre_mix)

    def forward(
        self,
        input_ids: torch.Tensor,
        target_hidden_states: torch.Tensor,
        loss_mask: torch.Tensor,
        target_last_hidden_states: Optional[torch.Tensor] = None,
    ) -> DSparkForwardOutput:
        bsz, seq_len = input_ids.shape
        device = input_ids.device

        anchor_positions, block_keep_mask = sample_anchor_positions(
            seq_len=seq_len,
            loss_mask=loss_mask,
            num_anchors=self.num_anchors,
            device=device,
        )
        noise_embedding = create_noise_embed(
            self.embed_tokens,
            input_ids,
            anchor_positions,
            block_keep_mask,
            mask_token_id=self.mask_token_id,
            block_size=self.block_size,
        )
        ctx_pos = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, -1)
        dft_pos = create_position_ids(anchor_positions, self.block_size)

        main_x = self.main_norm(self.main_proj(target_hidden_states))
        ctx_cos_sin = self.rotary_emb(ctx_pos)
        dft_cos_sin = self.rotary_emb(dft_pos)

        streams, pre_mix = self._init_streams_and_pre_mix(noise_embedding)
        for layer in self.layers:
            streams, pre_mix = layer.forward_packed(
                streams=streams,
                pre_mix=pre_mix,
                target_hidden_states=main_x,
                ctx_cos_sin=ctx_cos_sin,
                dft_cos_sin=dft_cos_sin,
                anchor_positions=anchor_positions,
                block_keep_mask=block_keep_mask,
                block_size=self.block_size,
            )
        out_hidden = self._finalize_streams(streams, pre_mix)

        num_blocks = anchor_positions.size(1)
        out_4d = out_hidden.reshape(bsz, num_blocks, self.block_size, -1)

        label_offsets = torch.arange(1, self.block_size + 1, device=device).view(1, 1, -1)
        label_indices = anchor_positions.unsqueeze(-1) + label_offsets
        safe_labels = torch.where(
            block_keep_mask.unsqueeze(-1),
            label_indices.clamp(max=seq_len - 1),
            torch.zeros_like(label_indices),
        )
        target_ids = torch.gather(input_ids.unsqueeze(1).expand(-1, num_blocks, -1), 2, safe_labels)

        aligned_target_logits = None
        if target_last_hidden_states is not None:
            pred_idx = (safe_labels - 1).clamp(min=0)
            aligned_th = torch.gather(
                target_last_hidden_states.unsqueeze(1).expand(-1, num_blocks, -1, -1),
                2,
                pred_idx.unsqueeze(-1).expand(-1, -1, -1, target_last_hidden_states.size(-1)),
            )
            aligned_target_logits = self.compute_logits(aligned_th)

        eval_mask = build_eval_mask(
            seq_len=seq_len,
            loss_mask=loss_mask,
            label_indices=label_indices,
            safe_label_indices=safe_labels,
            block_keep_mask=block_keep_mask,
        )
        anchor_toks = torch.gather(input_ids, 1, anchor_positions)
        prev_toks = torch.cat([anchor_toks.unsqueeze(-1), target_ids[:, :, :-1]], dim=-1)

        draft_logits = self.compute_logits(out_hidden).reshape(bsz, num_blocks, self.block_size, -1)
        if self.markov_head is not None:
            draft_logits = self.markov_head.apply_block_logits(
                draft_logits,
                token_ids=prev_toks,
                hidden_states=out_4d,
            )

        log_sampler_stats(
            seq_len=seq_len,
            loss_mask=loss_mask,
            block_keep_mask=block_keep_mask,
            eval_mask=eval_mask,
            block_size=self.block_size,
            num_anchors=self.num_anchors,
        )

        conf_pred = self.predict_confidence_step(out_4d, prev_token_ids=prev_toks)
        # Training forward produces `[B, num_blocks, block_size, 1]` from the `[..., 1]` linear head;
        # drop ONLY the trailing unit dim so loss targets `[B, num_blocks, block_size]` align.
        if conf_pred is not None and conf_pred.ndim == 4 and conf_pred.size(-1) == 1:
            conf_pred = conf_pred.squeeze(-1)
        return DSparkForwardOutput(
            draft_logits=draft_logits,
            target_ids=target_ids,
            eval_mask=eval_mask,
            block_keep_mask=block_keep_mask,
            confidence_pred=conf_pred,
            aligned_target_logits=aligned_target_logits,
        )


__all__ = [
    "DeepSeekRMSNorm",
    "DeepSeekSwiGLUMLP",
    "DeepSeekV41DSparkDecoderLayer",
    "DeepSeekV41DSparkModel",
    "DeepSeekV41MLASWAAttention",
    "DeepSeekV41MoEFFN",
    "DeepSeekV41MoERouterGate",
    "DeepSeekV41SinglePassMHC",
    "SingleLinearAcceptPredictor",
    "apply_tail_rope",
    "create_dsv41_dspark_block_mask",
]
