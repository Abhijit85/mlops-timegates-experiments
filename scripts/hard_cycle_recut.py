#!/usr/bin/env python3
"""Re-cut the baseline comparison onto the hard (near-threshold) cycles."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from baseline_comparison import run_all_gates, summarize  # noqa: E402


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
        obj.setdefault("cycle_id", idx)
        obj.setdefault("cycle_seed", idx)
        cycles.append(obj)
    return cycles


def hard_mask(cycles: List[Dict[str, Any]], band: float, theta_override: float | None) -> np.ndarray:
    flags = []
    for cycle in cycles:
        theta = float(theta_override if theta_override is not None else cycle["theta"])
        acc = float((cycle["predictions"] == cycle["labels"]).mean())
        flags.append(abs(acc - theta) <= band)
    return np.asarray(flags, dtype=bool)


def _cols(df: pd.DataFrame) -> pd.DataFrame:
    keep = [
        "method",
        "n_cycles",
        "mean_n_used",
        "fraction_of_full_mean",
        "agreement_pt",
        "silent_mispromote_pt",
        "false_hold_pt",
    ]
    return df[keep]


def fraction_sweep_table(cycles: List[Dict[str, Any]], hard: List[Dict[str, Any]], fractions: Sequence[float]) -> pd.DataFrame:
    rows = []
    for fraction in fractions:
        summary = summarize(run_all_gates(hard, fraction=fraction))
        summary = _cols(summary).copy()
        summary.insert(0, "fraction", fraction)
        rows.append(summary)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pool", required=True, help="pool JSONL with probs/scores")
    ap.add_argument("--band", type=float, default=0.05, help="hard cycle if |full_pool_acc - theta| <= band")
    ap.add_argument("--fraction", type=float, default=0.05, help="TimeGate slice fraction")
    ap.add_argument("--fraction-sweep", type=float, nargs="+", default=None, help="optional list of fractions to sweep on the hard subset")
    ap.add_argument("--out-prefix", default=None, help="optional CSV output prefix")
    args = ap.parse_args()

    cycles = load_pool(args.pool)
    mask = hard_mask(cycles, args.band, theta_override=None)
    hard = [cycle for cycle, keep in zip(cycles, mask) if keep]

    print(
        f"Total cycles: {len(cycles)} | hard (|acc-theta|<= {args.band}): {len(hard)} "
        f"({len(hard)/max(len(cycles),1):.0%})"
    )
    if not hard:
        print(
            "No hard cycles at this band; increase --band. The pool is an easy cluster, "
            "which is itself the finding to report."
        )
        return

    df_all = run_all_gates(cycles, fraction=args.fraction)
    df_hard = run_all_gates(hard, fraction=args.fraction)
    sum_all = summarize(df_all)
    sum_hard = summarize(df_hard)

    print("\n=== ALL cycles ===")
    print(_cols(sum_all).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\n=== HARD cycles (disagreement window) ===")
    print(_cols(sum_hard).to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    acc_by_id = {cycle["cycle_id"]: float((cycle["predictions"] == cycle["labels"]).mean()) for cycle in cycles}
    smp = df_hard[df_hard["silent_mispromote"] == 1].copy()
    print("\n=== SILENT-MISPROMOTE forensics (hard cycles) ===")
    if smp.empty:
        print("None on the hard subset.")
    else:
        smp["full_pool_acc"] = smp["cycle_id"].map(acc_by_id)
        cols = ["cycle_id", "method", "n_used", "full_pool_acc", "theta"]
        print(
            smp[cols]
            .sort_values(["method", "cycle_id"])
            .to_string(index=False, float_format=lambda x: f"{x:.3f}")
        )

    if args.fraction_sweep:
        sweep = fraction_sweep_table(cycles, hard, args.fraction_sweep)
        print("\n=== HARD-cycle fraction sweep ===")
        print(sweep.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        if args.out_prefix:
            sweep.to_csv(f"{args.out_prefix}_fraction_sweep.csv", index=False)

    if args.out_prefix:
        _cols(sum_all).to_csv(f"{args.out_prefix}_all.csv", index=False)
        _cols(sum_hard).to_csv(f"{args.out_prefix}_hard.csv", index=False)
        extra = ", " + f"{args.out_prefix}_fraction_sweep.csv" if args.fraction_sweep else ""
        print(f"\nsaved -> {args.out_prefix}_all.csv, {args.out_prefix}_hard.csv{extra}")


if __name__ == "__main__":
    main()
