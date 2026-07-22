#!/usr/bin/env python3
"""Real-data PPI-vs-TimeGate crossover via temperature scaling.

You cannot vary a fixed model's calibration across your datasets, but you can
simulate a spectrum of proxy calibration post-hoc by temperature-scaling the
stored softmax probabilities.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from core.ppi_gate import PPIGate  # noqa: E402
from core.stratified_gate import StratifiedGate  # noqa: E402


def temperature_scale(prob_matrix: np.ndarray, temperature: float) -> np.ndarray:
    """Return the max temperature-scaled probability per row."""
    p = np.clip(np.asarray(prob_matrix, dtype=float), 1e-8, 1.0)
    logits = np.log(p)
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    scaled = e / e.sum(axis=1, keepdims=True)
    return scaled.max(axis=1)


def load_pool(path: str) -> List[Dict[str, Any]]:
    cycles = []
    have_probs = True
    for idx, line in enumerate(Path(path).read_text().splitlines()):
        if not line.strip():
            continue
        obj = json.loads(line)
        obj["predictions"] = np.asarray(obj["predictions"], dtype=int)
        obj["labels"] = np.asarray(obj["labels"], dtype=int)
        if obj.get("probs") is not None:
            obj["probs"] = np.asarray(obj["probs"], dtype=float)
            if obj["probs"].ndim == 1:
                s = np.clip(obj["probs"], 1e-8, 1 - 1e-8)
                obj["probs"] = np.stack([s, 1.0 - s], axis=1)
                have_probs = False
        elif obj.get("scores") is not None:
            s = np.clip(np.asarray(obj["scores"], dtype=float), 1e-8, 1 - 1e-8)
            obj["probs"] = np.stack([s, 1.0 - s], axis=1)
            have_probs = False
        else:
            raise ValueError("Pool cycle needs either 'probs' or 'scores'.")
        obj.setdefault("cycle_id", idx)
        obj.setdefault("cycle_seed", idx)
        cycles.append(obj)
    if not have_probs:
        warnings.warn(
            "No full probability vectors found; temperature scaling uses a scalar "
            "[s, 1-s] approximation, so the sweep is qualitative only."
        )
    return cycles


def sweep(
    cycles: List[Dict[str, Any]],
    temperatures: List[float],
    n_labels: int,
    theta_override: float | None = None,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    oracle_promote = None
    for temperature in temperatures:
        agg = {method: {"agree": 0, "silent": 0} for method in ["timegate", "ppi++", "stratified"]}
        promotes = 0
        for idx, cycle in enumerate(cycles):
            theta = float(theta_override if theta_override is not None else cycle["theta"])
            correct = (cycle["predictions"] == cycle["labels"]).astype(int)
            scores = temperature_scale(cycle["probs"], temperature)
            full = "promote" if correct.mean() >= theta else "hold"
            promotes += int(full == "promote")
            seed = int(cycle.get("cycle_seed", idx))
            sl = np.random.default_rng(seed).choice(
                len(correct), size=min(n_labels, len(correct)), replace=False
            )
            predictions = correct
            labels = np.ones(len(correct), dtype=int)
            dec = {
                "timegate": "promote" if correct[sl].mean() >= theta else "hold",
                "ppi++": PPIGate(theta).decide(predictions, labels, scores, n_labels, seed).decision,
                "stratified": StratifiedGate(theta, n_strata=5).decide(
                    predictions, labels, scores, n_labels, seed
                ).decision,
            }
            for method, decision in dec.items():
                agg[method]["agree"] += int(decision == full)
                agg[method]["silent"] += int(decision == "promote" and full == "hold")
        n = len(cycles)
        oracle_promote = promotes / n
        for method in agg:
            rows.append(
                {
                    "temperature": temperature,
                    "method": method,
                    "agreement": agg[method]["agree"] / n,
                    "silent_mispromote": agg[method]["silent"] / n,
                }
            )
    df = pd.DataFrame(rows)
    df.attrs["oracle_promote_rate"] = oracle_promote
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pool", required=True, help="pool JSONL with probs/scores")
    ap.add_argument("--n-labels", type=int, default=30)
    ap.add_argument("--theta", type=float, default=None, help="override per-cycle theta")
    ap.add_argument(
        "--temperatures",
        type=float,
        nargs="+",
        default=[0.25, 0.5, 1.0, 2.0, 4.0, 8.0],
    )
    ap.add_argument("--out", default=None, help="optional CSV output path")
    args = ap.parse_args()

    cycles = load_pool(args.pool)
    df = sweep(cycles, args.temperatures, args.n_labels, args.theta)
    opr = df.attrs["oracle_promote_rate"]

    print(
        f"SANITY oracle promote-rate = {opr:.3f} "
        f"({'OK: near-threshold' if 0.2 <= opr <= 0.8 else 'WARNING: easy cluster, sweep uninformative'})"
    )
    print("\n=== AGREEMENT vs full-pool oracle (by temperature; T>1 flattens, T<1 sharpens) ===")
    print(
        df.pivot(index="temperature", columns="method", values="agreement")
        [["timegate", "ppi++", "stratified"]]
        .to_string(float_format=lambda x: f"{x:.3f}")
    )
    print("\n=== SILENT-MISPROMOTE rate ===")
    print(
        df.pivot(index="temperature", columns="method", values="silent_mispromote")
        [["timegate", "ppi++", "stratified"]]
        .to_string(float_format=lambda x: f"{x:.3f}")
    )
    if args.out:
        df.to_csv(args.out, index=False)
        print(f"\nsaved -> {args.out}")


if __name__ == "__main__":
    main()
