"""Predecessor-conditioned Top-K Candidate Selector (standard bilinear + DeepSpec residual RNN state)."""

from __future__ import annotations

import torch
from torch import nn

from deepspec.utils.sampling import logits_to_probs, sample_from_probs


class CandidateSelector(nn.Module):
    """
    Standard DFlash2 rank-R predecessor-conditioned Top-K path selector.

    Scores unary Top-K candidates at slot `t` conditioned on predecessor token `a`:
      `S_t(a, b) = U_t(b) + <A(a) * H(h_t), B(b)>`
    """

    def __init__(
        self,
        *,
        vocab_size: int,
        hidden_size: int,
        selector_rank: int = 256,
        selector_top_k: int = 16,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.rank = int(selector_rank)
        self.top_k = int(selector_top_k)
        self.selector_type = "standard"

        self.predecessor_codebook = nn.Embedding(self.vocab_size, self.rank)
        self.successor_codebook = nn.Embedding(self.vocab_size, self.rank)
        self.hidden_projection = nn.Linear(self.hidden_size, self.rank, bias=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            nn.init.normal_(self.predecessor_codebook.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.successor_codebook.weight)
            nn.init.normal_(self.hidden_projection.weight, mean=0.0, std=0.02)

    def reset_hybrid_parameters(self) -> None:
        """Hook for subclasses whose extra residual projections must stay zero-initialized."""

    def forward_train(
        self,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
        prev_token_ids: torch.Tensor,
        *,
        stop_gradient: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute teacher-forced K-way transition scores and rank-R context features for training.

        Returns:
            selector_scores : `[B, num_anchors, proposal_len, K]` (float32)
            candidate_ids   : `[B, num_anchors, proposal_len, K]` (int64)
            context_features: `[B, num_anchors, proposal_len, R]` (float32, feeds confidence head)
        """
        u_in = unary_logits.detach() if stop_gradient else unary_logits
        h_in = hidden_states.detach() if stop_gradient else hidden_states

        k = min(self.top_k, u_in.size(-1))
        unary_topk, candidate_ids = torch.topk(u_in.float(), k, dim=-1, sorted=False)

        h_proj = self.hidden_projection(h_in).float()
        pred_emb = self.predecessor_codebook(prev_token_ids.long()).float()
        ctx_vec = pred_emb * h_proj
        succ_emb = self.successor_codebook(candidate_ids).float()

        transition_delta = torch.einsum("bntr,bntkr->bntk", ctx_vec, succ_emb)
        return unary_topk + transition_delta, candidate_ids, ctx_vec

    @torch.no_grad()
    def select_block(
        self,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
        anchor_ids: torch.Tensor,
        *,
        temperature: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sequential path walk across unary Top-K candidates for inference & BaseEvaluator.

        Returns:
            selected_tokens : `[B, proposal_len]`
            full_draft_probs: `[B, proposal_len, V]`
            context_features: `[B, proposal_len, R]` (along the realized path, feeds confidence head)
        """
        bsz, prop_len, vocab = unary_logits.shape
        k = min(self.top_k, vocab)
        unary_topk, candidates = torch.topk(unary_logits.float(), k, dim=-1, sorted=False)
        h_proj = self.hidden_projection(hidden_states).float()

        predecessor = anchor_ids.long()
        chosen_tokens: list[torch.Tensor] = []
        chosen_ctx: list[torch.Tensor] = []
        full_probs = torch.zeros(
            (bsz, prop_len, vocab),
            device=unary_logits.device,
            dtype=torch.float32,
        )

        for pos in range(prop_len):
            pred_emb = self.predecessor_codebook(predecessor).float()
            ctx_step = pred_emb * h_proj[:, pos]
            chosen_ctx.append(ctx_step)

            succ_emb = self.successor_codebook(candidates[:, pos]).float()
            scores = unary_topk[:, pos] + torch.einsum("br,bkr->bk", ctx_step, succ_emb)
            step_q = logits_to_probs(scores.unsqueeze(1), float(temperature)).squeeze(1)
            if temperature <= 0.0:
                chosen_k_idx = torch.argmax(scores, dim=-1, keepdim=True)
            else:
                chosen_k_idx = sample_from_probs(step_q.unsqueeze(1))
            predecessor = candidates[:, pos].gather(-1, chosen_k_idx).squeeze(-1)
            chosen_tokens.append(predecessor)
            full_probs[:, pos, :].scatter_(-1, candidates[:, pos], step_q)

        return (
            torch.stack(chosen_tokens, dim=1),
            full_probs,
            torch.stack(chosen_ctx, dim=1),
        )


class RNNTopKSelector(CandidateSelector):
    """
    DeepSpec + DFlash2 Residual Recurrent Selector (`+2.03M` params = `+0.51%` over standard DFlash2):

    Parameterizes the rank-R transition context at slot `t` as:
      `ctx_t = A(x_{t-1}) * H(h_t) + W_rnn(tanh(o_t))`
    where `(s_t, o_t) = GRU(s_{t-1}, A(x_{t-1}), h_t)` tracks the full intra-block prefix `x_{0..t-1}`,
    and `W_rnn` (`rnn_out_proj`) is **zero-initialized**.

    Why residual + zero-init `rnn_out_proj`:
    When warm-starting from an existing 81-tensor DFlash2 checkpoint (`RadixArk/Qwen4-35B-A3B-Dflash2`),
    all 81 pretrained tensors (`predecessor_codebook`, `successor_codebook`, `hidden_projection`, trunk)
    load intact and step 0 reproduces standard DFlash2 bit-identically (`W_rnn == 0`) instead of
    multiplying random RNN activations against a pretrained non-zero `successor_codebook`.
    """

    def __init__(
        self,
        *,
        vocab_size: int,
        hidden_size: int,
        selector_rank: int = 256,
        selector_top_k: int = 16,
    ) -> None:
        super().__init__(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            selector_rank=selector_rank,
            selector_top_k=selector_top_k,
        )
        self.selector_type = "rnn"
        self.joint_proj = nn.Linear(
            2 * self.rank + self.hidden_size,
            3 * self.rank,
        )
        self.rnn_out_proj = nn.Linear(self.rank, self.rank, bias=False)
        self.reset_hybrid_parameters()

    def reset_hybrid_parameters(self) -> None:
        with torch.no_grad():
            nn.init.normal_(self.joint_proj.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.joint_proj.bias)
            nn.init.zeros_(self.rnn_out_proj.weight)

    def _rnn_step(
        self,
        state: torch.Tensor,
        prev_emb: torch.Tensor,
        h_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z = torch.cat([state, prev_emb, h_t], dim=-1)
        gate_raw, cand_raw, out_raw = self.joint_proj(z).chunk(3, dim=-1)
        gate = torch.sigmoid(gate_raw)
        new_state = gate * state + (1.0 - gate) * torch.tanh(cand_raw)
        rnn_delta = self.rnn_out_proj(torch.tanh(out_raw))
        return new_state, rnn_delta

    def forward_train(
        self,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
        prev_token_ids: torch.Tensor,
        *,
        stop_gradient: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u_in = unary_logits.detach() if stop_gradient else unary_logits
        h_in = hidden_states.detach() if stop_gradient else hidden_states

        k = min(self.top_k, u_in.size(-1))
        unary_topk, candidate_ids = torch.topk(u_in.float(), k, dim=-1, sorted=False)
        h_proj = self.hidden_projection(h_in).float()

        bsz, n_blk, prop_len, _ = h_in.shape
        state = torch.zeros(
            (bsz, n_blk, self.rank),
            device=h_in.device,
            dtype=h_in.dtype,
        )
        ctx_steps: list[torch.Tensor] = []
        for pos in range(prop_len):
            prev_emb = self.predecessor_codebook(prev_token_ids[:, :, pos].long()).to(h_in.dtype)
            state, rnn_delta = self._rnn_step(state, prev_emb, h_in[:, :, pos, :])
            base_ctx = prev_emb.float() * h_proj[:, :, pos, :]
            ctx_steps.append(base_ctx + rnn_delta.float())

        ctx_all = torch.stack(ctx_steps, dim=2)  # [B, N, P, R]
        succ_emb = self.successor_codebook(candidate_ids).float()
        transition_delta = torch.einsum("bntr,bntkr->bntk", ctx_all, succ_emb)
        return unary_topk + transition_delta, candidate_ids, ctx_all

    @torch.no_grad()
    def select_block(
        self,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
        anchor_ids: torch.Tensor,
        *,
        temperature: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, prop_len, vocab = unary_logits.shape
        k = min(self.top_k, vocab)
        unary_topk, candidates = torch.topk(unary_logits.float(), k, dim=-1, sorted=False)
        h_proj = self.hidden_projection(hidden_states).float()

        state = torch.zeros((bsz, self.rank), device=hidden_states.device, dtype=hidden_states.dtype)
        predecessor = anchor_ids.long()
        chosen_tokens: list[torch.Tensor] = []
        chosen_ctx: list[torch.Tensor] = []
        full_probs = torch.zeros((bsz, prop_len, vocab), device=unary_logits.device, dtype=torch.float32)

        for pos in range(prop_len):
            prev_emb = self.predecessor_codebook(predecessor).to(hidden_states.dtype)
            state, rnn_delta = self._rnn_step(state, prev_emb, hidden_states[:, pos, :])
            ctx_step = prev_emb.float() * h_proj[:, pos] + rnn_delta.float()
            chosen_ctx.append(ctx_step)

            succ_emb = self.successor_codebook(candidates[:, pos]).float()
            scores = unary_topk[:, pos] + torch.einsum("br,bkr->bk", ctx_step, succ_emb)
            step_q = logits_to_probs(scores.unsqueeze(1), float(temperature)).squeeze(1)
            if temperature <= 0.0:
                chosen_k_idx = torch.argmax(scores, dim=-1, keepdim=True)
            else:
                chosen_k_idx = sample_from_probs(step_q.unsqueeze(1))
            predecessor = candidates[:, pos].gather(-1, chosen_k_idx).squeeze(-1)
            chosen_tokens.append(predecessor)
            full_probs[:, pos, :].scatter_(-1, candidates[:, pos], step_q)

        return (
            torch.stack(chosen_tokens, dim=1),
            full_probs,
            torch.stack(chosen_ctx, dim=1),
        )


def build_candidate_selector(config) -> CandidateSelector:
    selector_type = str(getattr(config, "selector_type", "standard")).lower()
    kwargs = dict(
        vocab_size=int(config.vocab_size),
        hidden_size=int(config.hidden_size),
        selector_rank=int(getattr(config, "selector_rank", 256)),
        selector_top_k=int(getattr(config, "selector_top_k", 16)),
    )
    if selector_type == "standard":
        return CandidateSelector(**kwargs)
    if selector_type == "rnn":
        return RNNTopKSelector(**kwargs)
    raise ValueError(f"Unsupported selector_type: {selector_type!r}")


__all__ = [
    "CandidateSelector",
    "RNNTopKSelector",
    "build_candidate_selector",
]
