#!/usr/bin/env python3
"""Head-to-head comparison of TIMEGATE against statistical baselines.

Given a pool of cycle records, this script runs:

1. TIMEGATE, random partial slice at fraction f;
2. CIGate with Wilson intervals;
3. CIGate with Clopper-Pearson intervals;
4. CIWidthStopping;
5. SPRT;
6. FixedBudgetBinomial;
7. ConfSeqGate;
8. PPIGate;
9. StratifiedGate.

It reports per-gate cost, empirical false-promote and false-hold rates,
silent-mis-promotion rate, and agreement with the full-evaluation decision.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from core.binomial_intervals import wilson  # noqa: E402
from core.ci_gates import CIGate, CIWidthStoppingGate  # noqa: E402
from core.confidence_sequence import ConfSeqGate  # noqa: E402
from core.fixed_binomial import FixedBudgetBinomial  # noqa: E402
from core.ppi_gate import PPIGate  # noqa: E402
from core.sprt import SPRT  # noqa: E402
from core.stratified_gate import StratifiedGate  # noqa: E402


@dataclass(frozen=True)
class TimegateResult:
    decision: str
    n_used: int
    correct: int
    method: str = "timegate"


class Timegate:
    """Reference implementation matching the paper's fixed-slice protocol."""

    def __init__(self, theta: float, fraction: float = 0.10, rng_seed: int = 0):
        self.theta = theta
        self.fraction = fraction
        self.rng_seed = rng_seed

    def decide(self, predictions: np.ndarray, labels: np.ndarray) -> TimegateResult:
        n_total = len(predictions)
        n = max(1, int(round(self.fraction * n_total)))
        rng = np.random.default_rng(self.rng_seed)
        idx = rng.choice(n_total, size=n, replace=False)
        correct = int((predictions[idx] == labels[idx]).sum())
        decision = "promote" if (correct / n) >= self.theta else "hold"
        return TimegateResult(decision, n, correct)


def decide_full(predictions: np.ndarray, labels: np.ndarray, theta: float) -> str:
    acc = float((predictions == labels).mean())
    return "promote" if acc >= theta else "hold"


def run_all_gates(
    cycles: Sequence[Dict[str, Any]],
    alpha: float = 0.05,
    ci_alpha: float = 0.05,
    fraction: float = 0.10,
    sprt_delta: float = 0.02,
    width_target: float = 0.05,
) -> pd.DataFrame:
    """Run each gate for each cycle and return a tidy long-format table."""
    rows: List[Dict[str, Any]] = []

    for cycle in cycles:
        preds = np.asarray(cycle["predictions"])
        labels = np.asarray(cycle["labels"])
        theta = float(cycle["theta"])
        n_total = len(preds)
        seed = int(cycle.get("cycle_seed", 0))
        rng = np.random.default_rng(seed)

        full_decision = decide_full(preds, labels, theta)
        order = rng.permutation(n_total)
        correct = (preds[order] == labels[order]).astype(int)

        def push(
            method: str,
            n_used: int,
            decision: str,
            extra: Dict[str, Any] | None = None,
        ) -> None:
            row = {
                "cycle_id": cycle["cycle_id"],
                "method": method,
                "n_used": int(n_used),
                "n_total": int(n_total),
                "decision": decision,
                "full_decision": full_decision,
                "agree": int(decision == full_decision),
                "silent_mispromote": int(
                    decision == "promote" and full_decision == "hold"
                ),
                "false_hold": int(decision == "hold" and full_decision == "promote"),
                "theta": theta,
            }
            if extra:
                row.update(extra)
            rows.append(row)

        tg = Timegate(theta=theta, fraction=fraction, rng_seed=seed).decide(preds, labels)
        push("timegate", tg.n_used, tg.decision)

        result = CIGate(theta, alpha=ci_alpha, method="wilson").decide_stream(
            correct, min_n=30, max_n=n_total
        )
        push(
            "ci-wilson",
            result.n_used,
            result.decision,
            {"ci_lo": result.ci.lo, "ci_hi": result.ci.hi},
        )

        result = CIGate(theta, alpha=ci_alpha, method="clopper-pearson").decide_stream(
            correct, min_n=30, max_n=n_total
        )
        push(
            "ci-cp",
            result.n_used,
            result.decision,
            {"ci_lo": result.ci.lo, "ci_hi": result.ci.hi},
        )

        result = CIWidthStoppingGate(
            theta, target_width=width_target, alpha=ci_alpha
        ).decide_stream(correct, max_n=n_total)
        push(
            "ci-width",
            result.n_used,
            result.decision,
            {"ci_lo": result.ci.lo, "ci_hi": result.ci.hi},
        )

        result = SPRT(theta, delta=sprt_delta, alpha=alpha, beta=alpha).decide_stream(
            correct, max_n=n_total
        )
        push("sprt", result.n_used, result.decision, {"llr": result.llr})

        result = ConfSeqGate(theta, alpha=ci_alpha).decide_stream(correct, min_n=30, max_n=n_total)
        push("conf-seq", result.n_used, result.decision, {"ci_lo": result.lo, "ci_hi": result.hi})

        n_fixed = max(1, int(round(fraction * n_total)))
        result = FixedBudgetBinomial(theta, alpha=alpha).decide_stream(correct, n_fixed)
        push("fixed-binom", result.n_used, result.decision, {"pvalue": result.pvalue})

        scores = cycle.get("scores")
        if scores is not None:
            scores = np.asarray(scores, dtype=float)
            ppi = PPIGate(theta, alpha=alpha).decide(
                preds, labels, scores, n=n_fixed, rng_seed=seed
            )
            push(
                "ppi++",
                ppi.n_used,
                ppi.decision,
                {
                    "estimate": ppi.estimate,
                    "ci_lo": ppi.lo,
                    "ci_hi": ppi.hi,
                    "lambda_hat": ppi.lambda_hat,
                },
            )

            stratified = StratifiedGate(theta, alpha=alpha, allocation="neyman").decide(
                preds, labels, scores, budget=n_fixed, rng_seed=seed
            )
            push(
                "stratified",
                stratified.n_used,
                stratified.decision,
                {"estimate": stratified.estimate, "ci_lo": stratified.lo, "ci_hi": stratified.hi},
            )

    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-method cost and risk with Wilson CIs on binary rates."""
    columns = [
        "method",
        "n_cycles",
        "mean_n_used",
        "median_n_used",
        "fraction_of_full_mean",
        "agreement_pt",
        "agreement_lo",
        "agreement_hi",
        "silent_mispromote_pt",
        "silent_mispromote_lo",
        "silent_mispromote_hi",
        "false_hold_pt",
        "false_hold_lo",
        "false_hold_hi",
    ]
    if df.empty:
        return pd.DataFrame(columns=columns)

    out = []
    for method, group in df.groupby("method"):
        n = len(group)
        agree_ci = wilson(int(group["agree"].sum()), n)
        smp_ci = wilson(int(group["silent_mispromote"].sum()), n)
        fh_ci = wilson(int(group["false_hold"].sum()), n)
        out.append(
            {
                "method": method,
                "n_cycles": n,
                "mean_n_used": float(group["n_used"].mean()),
                "median_n_used": float(group["n_used"].median()),
                "fraction_of_full_mean": float((group["n_used"] / group["n_total"]).mean()),
                "agreement_pt": agree_ci.point,
                "agreement_lo": agree_ci.lo,
                "agreement_hi": agree_ci.hi,
                "silent_mispromote_pt": smp_ci.point,
                "silent_mispromote_lo": smp_ci.lo,
                "silent_mispromote_hi": smp_ci.hi,
                "false_hold_pt": fh_ci.point,
                "false_hold_lo": fh_ci.lo,
                "false_hold_hi": fh_ci.hi,
            }
        )
    return pd.DataFrame(out, columns=columns).sort_values("mean_n_used").reset_index(drop=True)


def pareto_sweep(cycles: Sequence[Dict[str, Any]]) -> pd.DataFrame:
    """Sweep TIMEGATE fractions and statistical-baseline alpha levels."""
    rows = []
    fractions = [0.02, 0.05, 0.10, 0.20, 0.30, 0.50]
    alphas = [0.01, 0.025, 0.05, 0.10, 0.20]

    for fraction in fractions:
        summary = summarize(run_all_gates(cycles, fraction=fraction))
        for _, row in summary.iterrows():
            if row["method"] in ("timegate", "fixed-binom"):
                rows.append(
                    {**row.to_dict(), "knob_value": fraction, "knob_kind": "fraction"}
                )

    for alpha in alphas:
        summary = summarize(run_all_gates(cycles, alpha=alpha, ci_alpha=alpha))
        for _, row in summary.iterrows():
            if row["method"] in ("ci-wilson", "ci-cp", "ci-width", "sprt", "conf-seq"):
                rows.append({**row.to_dict(), "knob_value": alpha, "knob_kind": "alpha"})

    return pd.DataFrame(rows)


def load_cycles_jsonl(path: str) -> List[Dict[str, Any]]:
    """Load cycles from JSONL with predictions and labels stored as lists."""
    out = []
    with open(path) as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            obj["predictions"] = np.asarray(obj["predictions"], dtype=int)
            obj["labels"] = np.asarray(obj["labels"], dtype=int)
            if "scores" in obj and obj["scores"] is not None:
                obj["scores"] = np.asarray(obj["scores"], dtype=float)
            elif "probs" in obj and obj["probs"] is not None:
                probs = np.asarray(obj["probs"], dtype=float)
                if probs.ndim == 2:
                    obj["scores"] = probs.max(axis=1)
            out.append(obj)
    return out


def _synth_cycles(
    n_cycles: int = 100,
    n_val: int = 1000,
    theta: float = 0.85,
    seed: int = 0,
    include_scores: bool = False,
) -> List[Dict[str, Any]]:
    """Synthesize cycles near threshold for end-to-end smoke testing."""
    rng = np.random.default_rng(seed)
    cycles = []
    for i in range(n_cycles):
        true_p = theta + rng.normal(0, 0.03)
        true_p = float(np.clip(true_p, 0.5, 0.999))
        preds = (rng.random(n_val) < true_p).astype(int)
        labels = np.ones(n_val, dtype=int)
        cycle = {
            "cycle_id": i,
            "predictions": preds,
            "labels": labels,
            "theta": theta,
            "cycle_seed": i,
        }
        if include_scores:
            noise = rng.random(n_val)
            cycle["scores"] = np.clip(0.8 * preds + 0.2 * noise, 1e-4, 1 - 1e-4)
        cycles.append(cycle)
    return cycles


if __name__ == "__main__":
    cycles = _synth_cycles(n_cycles=40, n_val=500, theta=0.85)
    df = run_all_gates(cycles, fraction=0.10)
    summary = summarize(df)
    print("\n=== Per-method cost & risk (synthetic, theta=0.85) ===")
    cols = [
        "method",
        "mean_n_used",
        "fraction_of_full_mean",
        "agreement_pt",
        "agreement_lo",
        "agreement_hi",
        "silent_mispromote_pt",
        "silent_mispromote_lo",
        "silent_mispromote_hi",
    ]
    print(summary[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n=== Pareto sweep (first 12 rows) ===")
    pareto = pareto_sweep(cycles)
    print(
        pareto[
            [
                "method",
                "knob_kind",
                "knob_value",
                "fraction_of_full_mean",
                "silent_mispromote_pt",
            ]
        ]
        .head(12)
        .to_string(index=False, float_format=lambda x: f"{x:.3f}")
    )
