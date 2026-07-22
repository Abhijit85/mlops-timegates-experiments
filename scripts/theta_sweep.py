#!/usr/bin/env python3
"""Threshold sweep to find the operating regime where the decision is hard.

Fully post-hoc: re-evaluates fixed-budget and fast sequential gates across a
supplied theta grid or a grid derived from the pool's realized accuracies.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from core.fixed_binomial import FixedBudgetBinomial  # noqa: E402
from core.ppi_gate import PPIGate  # noqa: E402
from core.sprt import SPRT  # noqa: E402
from core.stratified_gate import StratifiedGate  # noqa: E402


def load_pool(path: str) -> List[Dict[str, Any]]:
    cycles = []
    for idx, line in enumerate(Path(path).read_text().splitlines()):
        if not line.strip():
            continue
        obj = json.loads(line)
        obj["predictions"] = np.asarray(obj["predictions"], dtype=int)
        obj["labels"] = np.asarray(obj["labels"], dtype=int)
        if obj.get("scores") is not None:
            obj["scores"] = np.asarray(obj["scores"], dtype=float)
        elif obj.get("probs") is not None:
            probs = np.asarray(obj["probs"], dtype=float)
            obj["scores"] = probs.max(axis=1) if probs.ndim == 2 else np.clip(probs, 0.0, 1.0)
        else:
            obj["scores"] = None
        obj.setdefault("cycle_id", idx)
        obj.setdefault("cycle_seed", idx)
        cycles.append(obj)
    return cycles


def theta_grid(cycles: List[Dict[str, Any]], n: int) -> np.ndarray:
    accs = np.array([(c["predictions"] == c["labels"]).mean() for c in cycles], dtype=float)
    lo = float(np.quantile(accs, 0.05))
    hi = float(np.quantile(accs, 0.95))
    if hi - lo < 1e-3:
        lo, hi = max(0.0, float(accs.mean() - 0.1)), min(1.0, float(accs.mean() + 0.1))
    return np.round(np.linspace(lo, hi, n), 4)


def cycle_decisions(correct: np.ndarray, scores: np.ndarray, theta: float, n_labels: int, seed: int) -> dict[str, str]:
    n_total = len(correct)
    n = max(1, min(n_labels, n_total))
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_total)
    perm = correct[order]
    idx = order[:n]
    predictions = correct
    labels = np.ones(n_total, dtype=int)
    return {
        "timegate": "promote" if correct[idx].mean() >= theta else "hold",
        "ppi++": PPIGate(theta).decide(predictions, labels, scores, n, seed).decision,
        "stratified": StratifiedGate(theta, n_strata=5).decide(predictions, labels, scores, n, seed).decision,
        "fixed-binom": FixedBudgetBinomial(theta).decide_stream(perm, n).decision,
        "sprt": SPRT(theta).decide_stream(perm).decision,
    }


def sweep(cycles: List[Dict[str, Any]], thetas: np.ndarray, fraction: float, methods: List[str]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    prepared = []
    for cycle in cycles:
        correct = (cycle["predictions"] == cycle["labels"]).astype(int)
        scores = cycle.get("scores")
        if scores is None:
            scores = np.full(len(correct), 0.5, dtype=float)
        else:
            scores = np.asarray(scores, dtype=float)
        prepared.append((correct, scores, int(cycle.get("cycle_seed", 0)), len(correct)))

    for theta in thetas:
        n_cycles = len(prepared)
        oracle_promote = sum(correct.mean() >= theta for correct, _, _, _ in prepared) / n_cycles
        agg = {m: {"agree": 0, "silent": 0, "false_hold": 0} for m in ["timegate", "ppi++", "stratified", "fixed-binom", "sprt"]}
        for correct, scores, seed, n_total in prepared:
            n_labels = max(1, int(round(fraction * n_total)))
            full = "promote" if correct.mean() >= theta else "hold"
            dec = cycle_decisions(correct, scores, float(theta), n_labels, seed)
            for method, decision in dec.items():
                decision = "hold" if decision == "abstain" else decision
                agg[method]["agree"] += int(decision == full)
                agg[method]["silent"] += int(decision == "promote" and full == "hold")
                agg[method]["false_hold"] += int(decision == "hold" and full == "promote")
        for method in agg:
            if methods and method not in methods:
                continue
            rows.append(
                {
                    "theta": float(theta),
                    "oracle_promote_rate": oracle_promote,
                    "method": method,
                    "agreement": agg[method]["agree"] / n_cycles,
                    "silent_mispromote": agg[method]["silent"] / n_cycles,
                    "false_hold": agg[method]["false_hold"] / n_cycles,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--n-theta", type=int, default=11)
    ap.add_argument("--theta-min", type=float, default=None)
    ap.add_argument("--theta-max", type=float, default=None)
    ap.add_argument("--fraction", type=float, default=0.05)
    ap.add_argument(
        "--methods",
        nargs="+",
        default=["timegate", "ppi++", "stratified", "fixed-binom", "sprt"],
    )
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cycles = load_pool(args.pool)
    if args.theta_min is not None and args.theta_max is not None:
        thetas = np.round(np.linspace(args.theta_min, args.theta_max, args.n_theta), 4)
    else:
        thetas = theta_grid(cycles, args.n_theta)
    df = sweep(cycles, thetas, args.fraction, args.methods)

    opr = df.groupby("theta")["oracle_promote_rate"].first()
    hardest = float((opr - 0.5).abs().idxmin())
    print(f"theta grid: {thetas.tolist()}")
    print(f"hardest operating point: theta={hardest:.4f} (oracle promote-rate {opr.loc[hardest]:.3f})\n")

    piv = df.pivot(index="theta", columns="method", values="agreement")
    piv.insert(0, "oracle_promote", opr.values)
    print("=== AGREEMENT vs theta (with oracle promote-rate) ===")
    print(piv.to_string(float_format=lambda x: f"{x:.3f}"))
    print("\n=== SILENT-MISPROMOTE vs theta ===")
    print(df.pivot(index="theta", columns="method", values="silent_mispromote").to_string(float_format=lambda x: f"{x:.3f}"))
    print("\nAt the hardest theta:")
    hard = df[df["theta"] == hardest][["method", "agreement", "silent_mispromote", "false_hold"]]
    print(hard.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out, index=False)
        print(f"\nsaved -> {args.out}")


if __name__ == "__main__":
    main()
