#!/usr/bin/env python3
"""Self-contained PPI-vs-TimeGate calibration crossover.

Generates hard cycles whose accuracy distribution is centered on theta with
real spread, so decisions are non-trivial and the rules can separate.
Prints the oracle promote-rate as a sanity check: it should be near 0.5,
not near 0.95.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from core.ppi_gate import PPIGate
from core.stratified_gate import StratifiedGate


def beta_mean_kappa(mean: float, kappa: float, rng: np.random.Generator, size: int) -> np.ndarray:
    mean = float(np.clip(mean, 1e-3, 1 - 1e-3))
    return rng.beta(mean * kappa, (1 - mean) * kappa, size=size)


def make_cycle(
    a_t: float,
    n_val: int,
    calib: float,
    example_kappa: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    conf = np.clip(beta_mean_kappa(a_t, example_kappa, rng, n_val), 1e-4, 1 - 1e-4)
    correct = (rng.random(n_val) < conf).astype(int)
    scores = np.clip(calib * conf + (1 - calib) * rng.random(n_val), 1e-4, 1 - 1e-4)
    return correct, scores


def sweep(
    theta: float = 0.85,
    cycle_kappa: float = 60.0,
    example_kappa: float = 3.0,
    n_cycles: int = 300,
    n_val: int = 1000,
    n_labels: int = 30,
    seed: int = 0,
) -> pd.DataFrame:
    rows = []
    methods = ["timegate", "ppi++", "stratified"]

    for calib in [0.0, 0.3, 0.6, 0.9, 0.99]:
        rng = np.random.default_rng(seed)
        accs = beta_mean_kappa(theta, cycle_kappa, rng, n_cycles)
        agg = {method: {"agree": 0, "silent": 0} for method in methods}
        oracle_promotes = 0

        for i in range(n_cycles):
            correct, scores = make_cycle(float(accs[i]), n_val, calib, example_kappa, rng)
            predictions = correct
            labels = np.ones(n_val, dtype=int)
            full = "promote" if correct.mean() >= theta else "hold"
            oracle_promotes += int(full == "promote")
            sl = np.random.default_rng(i).choice(n_val, size=n_labels, replace=False)
            dec = {
                "timegate": "promote" if correct[sl].mean() >= theta else "hold",
                "ppi++": PPIGate(theta).decide(predictions, labels, scores, n_labels, i).decision,
                "stratified": StratifiedGate(theta, n_strata=5).decide(
                    predictions, labels, scores, n_labels, i
                ).decision,
            }
            for method, decision in dec.items():
                agg[method]["agree"] += int(decision == full)
                agg[method]["silent"] += int(decision == "promote" and full == "hold")

        for method in methods:
            rows.append(
                {
                    "calibration": calib,
                    "method": method,
                    "agreement": agg[method]["agree"] / n_cycles,
                    "silent_mispromote": agg[method]["silent"] / n_cycles,
                }
            )
        rows.append(
            {
                "calibration": calib,
                "method": "_oracle_promote_rate",
                "agreement": oracle_promotes / n_cycles,
                "silent_mispromote": np.nan,
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    df = sweep()
    sanity = df[df.method == "_oracle_promote_rate"][["calibration", "agreement"]]
    print("SANITY oracle promote-rate (want ~0.5, hard regime):")
    print(sanity.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    core = df[df.method != "_oracle_promote_rate"]
    print("\n=== AGREEMENT (hard cycles centered on theta, 30 labels/1000) ===")
    print(
        core.pivot(index="calibration", columns="method", values="agreement")
        [["timegate", "ppi++", "stratified"]]
        .to_string(float_format=lambda x: f"{x:.3f}")
    )
    print("\n=== SILENT-MISPROMOTE ===")
    print(
        core.pivot(index="calibration", columns="method", values="silent_mispromote")
        [["timegate", "ppi++", "stratified"]]
        .to_string(float_format=lambda x: f"{x:.3f}")
    )

    out = ROOT / "logs" / "calibration_sweep_synth.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\nsaved -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
