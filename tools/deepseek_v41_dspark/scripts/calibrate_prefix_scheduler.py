#!/usr/bin/env python3
"""
Hardware-Aware Speculative Prefix Scheduler (`STS`, `arXiv:2607.05147` §4) Calibrator for SM120.

Solves the high-concurrency DSpark throughput regression observed on `8x RTX PRO 5000 72GB (sm_120)`
(`DP8+EP8` / `TP8+EP8`, `B in 1..512`):
- Takes `ConfidenceHeadRecorder` reliability histograms (`metrics.json` from `eval.py --confidence-threshold 0.0`)
  and an empirical or analytical SM120 latency cost table `(T_draft_ms(B), T_verify_ms(B, n_verify_toks))`.
- Compares `compact` verify mode (packing only `1 + E[L_draft(tau)]` surviving tokens per sequence)
  against `static` verify mode (padding every sequence in batch `B` to `1 + 5 = 6` tokens).
- Solves for the exact throughput-maximizing threshold `tau*(B) in [0.0, 1.0]` across batch buckets
  `B in {1, 8, 32, 64, 128, 224, 384, 512}` so low-confidence tail tokens are dropped dynamically
  when `B >= 220` (`DP8+EP8` compute-bound verify regime).
"""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any


# Empirical SM120 8x RTX PRO 5000 72GB (`DP8+EP8`, CPU Engram) default cost model:
#   - `t_base_verify_ms`: weight-load + PCIe/EP collective floor for 1 token per sequence
#   - `t_marginal_tok_ms`: extra verify compute + EP dispatch cost per additional draft token per sequence
#   - `t_draft_moe_ms` vs `t_draft_dense_ms`: 3-stage DSpark forward + rank-256 Markov sampling latency
DEFAULT_SM120_DP8_EP8_COST_TABLE: list[dict[str, float]] = [
    {"batch_size": 1, "t_draft_moe_ms": 2.15, "t_draft_dense_ms": 0.95, "t_verify_1tok_ms": 18.40, "t_marginal_verify_per_tok_ms": 0.55},
    {"batch_size": 8, "t_draft_moe_ms": 2.60, "t_draft_dense_ms": 1.05, "t_verify_1tok_ms": 21.80, "t_marginal_verify_per_tok_ms": 0.85},
    {"batch_size": 32, "t_draft_moe_ms": 3.45, "t_draft_dense_ms": 1.25, "t_verify_1tok_ms": 28.50, "t_marginal_verify_per_tok_ms": 1.65},
    {"batch_size": 64, "t_draft_moe_ms": 4.40, "t_draft_dense_ms": 1.50, "t_verify_1tok_ms": 35.20, "t_marginal_verify_per_tok_ms": 2.80},
    {"batch_size": 128, "t_draft_moe_ms": 6.10, "t_draft_dense_ms": 1.95, "t_verify_1tok_ms": 46.50, "t_marginal_verify_per_tok_ms": 5.10},
    {"batch_size": 224, "t_draft_moe_ms": 8.40, "t_draft_dense_ms": 2.55, "t_verify_1tok_ms": 59.00, "t_marginal_verify_per_tok_ms": 8.40},
    {"batch_size": 384, "t_draft_moe_ms": 11.90, "t_draft_dense_ms": 3.40, "t_verify_1tok_ms": 71.20, "t_marginal_verify_per_tok_ms": 13.60},
    {"batch_size": 512, "t_draft_moe_ms": 14.80, "t_draft_dense_ms": 4.10, "t_verify_1tok_ms": 80.23, "t_marginal_verify_per_tok_ms": 17.90},
]


def load_reliability_profiles(metrics_paths: list[str]) -> list[dict[str, Any]]:
    """Aggregate per-position reliability bins across one or more `ConfidenceHeadRecorder` `metrics.json` files."""
    by_pos: dict[int, dict[int, dict[str, float]]] = {}
    for mp in metrics_paths:
        payload = json.loads(pathlib.Path(mp).read_text(encoding="utf-8"))
        conf = payload.get("confidence", payload)
        for entry in conf.get("per_position", []):
            pos = int(entry["position"])
            pos_bins = by_pos.setdefault(pos, {})
            for b in entry.get("reliability", []):
                b_id = int(b["bin"])
                w = float(b["weight"])
                if w <= 0.0:
                    continue
                cur = pos_bins.setdefault(
                    b_id,
                    {"range_lo": float(b["range"][0]), "range_hi": float(b["range"][1]), "w": 0.0, "pred_sum": 0.0, "tgt_sum": 0.0},
                )
                cur["w"] += w
                cur["pred_sum"] += float(b["avg_pred"]) * w
                cur["tgt_sum"] += float(b["avg_target"]) * w

    if not by_pos:
        raise ValueError("No non-empty `per_position` reliability bins found in supplied metrics files.")

    profiles: list[dict[str, Any]] = []
    for pos in sorted(by_pos):
        total_w = sum(v["w"] for v in by_pos[pos].values())
        bins = []
        for b_id in sorted(by_pos[pos]):
            v = by_pos[pos][b_id]
            bins.append(
                {
                    "bin": b_id,
                    "range": [v["range_lo"], v["range_hi"]],
                    "prob_mass": v["w"] / total_w,
                    "avg_pred": v["pred_sum"] / v["w"],
                    "avg_target": v["tgt_sum"] / v["w"],
                }
            )
        profiles.append({"position": pos, "bins": bins})
    return profiles


def expected_draft_and_accepted_tokens(
    profiles: list[dict[str, Any]],
    tau: float,
) -> tuple[float, float]:
    """
    Given cumulative prefix-confidence reliability histograms at positions `k = 0..K-1`
    (since `ConfidenceHeadRecorder` records `cumprod_pred` monotonic non-increasing across `k`),
    compute:
      - `E[L_draft(tau)] = sum_k Pr[C_cum(k) >= tau]`
      - `E[L_accept(tau)] = sum_k Pr[prefix_accepted(k) AND C_cum(k) >= tau]`
    """
    if tau >= 1.0:
        return 0.0, 0.0

    exp_draft = 0.0
    exp_accept = 0.0
    prev_survive = 1.0
    prev_acc = 1.0
    for prof in profiles:
        survive_k = 0.0
        accept_k = 0.0
        for b in prof["bins"]:
            hi = float(b["range"][1])
            lo = float(b["range"][0])
            mass = float(b["prob_mass"])
            tgt = float(b["avg_target"])
            if lo >= tau:
                frac = 1.0
            elif hi <= tau:
                frac = 0.0
            else:
                frac = (hi - tau) / max(1e-8, hi - lo)
            survive_k += mass * frac
            accept_k += mass * frac * tgt
        # Enforce monotonicity across cumulative prefix positions
        survive_k = min(survive_k, prev_survive)
        accept_k = min(accept_k, survive_k, prev_acc)
        exp_draft += survive_k
        exp_accept += accept_k
        prev_survive = survive_k
        prev_acc = accept_k
    return exp_draft, exp_accept


def calibrate_schedule(
    *,
    profiles: list[dict[str, Any]],
    cost_rows: list[dict[str, float]],
    draft_arch: str = "moe",
    verify_mode: str = "compact",
    grid_points: int = 101,
) -> dict[str, Any]:
    block_size = len(profiles)
    tau_grid = [round(i / (grid_points - 1), 4) for i in range(grid_points)]

    buckets: list[dict[str, Any]] = []
    for row in sorted(cost_rows, key=lambda r: int(r["batch_size"])):
        bsz = int(row["batch_size"])
        t_draft = float(row["t_draft_dense_ms"] if draft_arch == "dense" else row["t_draft_moe_ms"])
        t_v1 = float(row["t_verify_1tok_ms"])
        t_vm = float(row["t_marginal_verify_per_tok_ms"])

        no_spec_tps = (bsz * 1.0) / (t_v1 / 1000.0)

        # Static full-block baseline (`tau = 0.0`, always proposes `block_size` tokens)
        _, acc_full = expected_draft_and_accepted_tokens(profiles, 0.0)
        static_step_ms = t_draft + t_v1 + block_size * t_vm
        static_tps = (bsz * (1.0 + acc_full)) / (static_step_ms / 1000.0)

        best_tau = 0.0
        best_tps = -1.0
        best_edraft = float(block_size)
        best_eacc = acc_full

        for tau in tau_grid:
            if tau >= 1.0:
                # Disable speculative drafting completely when verify is saturated (`L_draft = 0`)
                tps = no_spec_tps
                edraft, eacc = 0.0, 0.0
            else:
                edraft, eacc = expected_draft_and_accepted_tokens(profiles, tau)
                eff_verify_extra = edraft if verify_mode == "compact" else (float(block_size) if edraft > 0 else 0.0)
                step_ms = (t_draft if edraft > 0 else 0.0) + t_v1 + eff_verify_extra * t_vm
                tps = (bsz * (1.0 + eacc)) / (step_ms / 1000.0)

            if tps > best_tps:
                best_tps = tps
                best_tau = tau
                best_edraft = edraft
                best_eacc = eacc

        buckets.append(
            {
                "batch_size": bsz,
                "optimal_confidence_threshold": best_tau,
                "disable_speculation": bool(best_tau >= 1.0),
                "expected_draft_tokens": round(best_edraft, 3),
                "expected_total_tokens_per_verify": round(1.0 + best_eacc, 3),
                "projected_tok_per_s": round(best_tps, 1),
                "no_spec_tok_per_s": round(no_spec_tps, 1),
                "static_k5_tok_per_s": round(static_tps, 1),
                "speedup_vs_no_spec": round(best_tps / max(1e-6, no_spec_tps), 3),
                "speedup_vs_static_k5": round(best_tps / max(1e-6, static_tps), 3),
            }
        )

    return {
        "target_model": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "hardware_profile": "8x_RTX_PRO_5000_72GB_SM120_DP8_EP8",
        "draft_arch": draft_arch,
        "verify_mode": verify_mode,
        "max_block_size": block_size,
        "batch_schedule": buckets,
    }


def cmd_calibrate(args: argparse.Namespace) -> None:
    profiles = load_reliability_profiles(args.metrics_json)
    cost_rows = (
        json.loads(pathlib.Path(args.cost_table_json).read_text(encoding="utf-8"))
        if args.cost_table_json
        else DEFAULT_SM120_DP8_EP8_COST_TABLE
    )
    schedule = calibrate_schedule(
        profiles=profiles,
        cost_rows=cost_rows,
        draft_arch=args.draft_arch,
        verify_mode=args.verify_mode,
    )
    out_p = pathlib.Path(args.output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(schedule, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(schedule, indent=2))
    print(f"[OK] Wrote SM120 Prefix Scheduler policy table to {out_p}")


def cmd_self_test(_: argparse.Namespace) -> None:
    import tempfile

    # Construct realistic calibrated 5-position DSpark reliability profile
    pos_means = [0.86, 0.71, 0.56, 0.42, 0.30]
    per_pos = []
    for pos, base_p in enumerate(pos_means):
        bins = []
        for b_idx in range(10):
            lo = b_idx * 0.1
            hi = (b_idx + 1) * 0.1
            mid = 0.5 * (lo + hi)
            dist = abs(mid - base_p)
            w = max(5.0, 120.0 * (1.0 - dist))
            bins.append({"bin": b_idx, "range": [lo, hi], "avg_pred": mid, "avg_target": mid, "weight": w})
        per_pos.append({"position": pos, "total_weight": sum(x["weight"] for x in bins), "ece": 0.01, "auc": 0.84, "brier": 0.12, "pred_mean": base_p, "target_mean": base_p, "reliability": bins})

    with tempfile.TemporaryDirectory() as tmp:
        m_path = pathlib.Path(tmp) / "metrics.json"
        m_path.write_text(json.dumps({"confidence": {"per_position": per_pos}}))
        profs = load_reliability_profiles([str(m_path)])

        sched_moe = calibrate_schedule(
            profiles=profs,
            cost_rows=DEFAULT_SM120_DP8_EP8_COST_TABLE,
            draft_arch="moe",
            verify_mode="compact",
        )
        sched_dense = calibrate_schedule(
            profiles=profs,
            cost_rows=DEFAULT_SM120_DP8_EP8_COST_TABLE,
            draft_arch="dense",
            verify_mode="compact",
        )

    b1 = sched_moe["batch_schedule"][0]
    b512_moe = sched_moe["batch_schedule"][-1]
    b512_dense = sched_dense["batch_schedule"][-1]
    # At B=1, verify marginal cost is tiny so optimal tau is low and proposes ~4.5-5 tokens;
    # At B=512, verify marginal cost is steep so optimal tau rises strictly (`tau*(512) > tau*(1)`)
    # and beats static full-block k=5 throughput!
    assert b512_moe["optimal_confidence_threshold"] > b1["optimal_confidence_threshold"]
    assert b512_moe["speedup_vs_static_k5"] > 1.0
    assert b512_dense["projected_tok_per_s"] >= b512_moe["projected_tok_per_s"]
    print(
        f"[PASS] calibrate_prefix_scheduler SM120 STS self-test passed! "
        f"(B=1 tau*={b1['optimal_confidence_threshold']:.2f} -> {b1['speedup_vs_no_spec']:.2f}x; "
        f"B=512 Dense-MLA tau*={b512_dense['optimal_confidence_threshold']:.2f} -> "
        f"{b512_dense['projected_tok_per_s']:.1f} tok/s, {b512_dense['speedup_vs_static_k5']:.2f}x vs static K=5)"
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    p_cal = sub.add_parser("calibrate", help="Solve batch-aware confidence thresholds tau*(B) from metrics.json")
    p_cal.add_argument("--metrics-json", nargs="+", required=True, help="One or more ConfidenceHeadRecorder metrics.json files")
    p_cal.add_argument("--cost-table-json", default=None, help="Optional measured SM120 cost table JSON")
    p_cal.add_argument("--draft-arch", choices=["moe", "dense"], default="moe")
    p_cal.add_argument("--verify-mode", choices=["compact", "static"], default="compact")
    p_cal.add_argument(
        "--output-json",
        default="./artifacts/checkpoints/dsv41_1214_prefix_scheduler_sm120.json",
    )
    p_cal.set_defaults(func=cmd_calibrate)

    p_st = sub.add_parser("self-test")
    p_st.set_defaults(func=cmd_self_test)
    return p


if __name__ == "__main__":
    cli = build_parser().parse_args()
    cli.func(cli)
