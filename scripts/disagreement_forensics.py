#!/usr/bin/env python3
"""Disagreement forensics for partial-vs-full promotion decisions.

For every cycle where the partial-evaluation decision disagrees with the
full-evaluation decision, this module extracts the quantities needed to
understand the failure mode:

* full accuracy, slice accuracy, theta, and signed distance to threshold;
* slice fraction at which the disagreement happened;
* whether the slice was nested or independently sampled;
* per-class slice composition vs. full composition with a chi-square test;
* whether the same cycle disagrees at multiple slice fractions.

This directly addresses Reviewer Q7 on slice construction and the broader
critique that silent mis-promotion claims need statistical anchoring.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from core.binomial_intervals import wilson  # noqa: E402


REQUIRED_DECISION_COLUMNS = {
    "cycle_id",
    "slice_fraction",
    "full_acc",
    "slice_acc",
    "theta",
    "full_decision",
    "slice_decision",
}


def disagreement_records(runs: pd.DataFrame) -> pd.DataFrame:
    """Return one row per cycle x slice_fraction where decisions disagree."""
    missing = REQUIRED_DECISION_COLUMNS - set(runs.columns)
    if missing:
        raise KeyError(f"Missing required columns: {sorted(missing)}")

    mask = runs["full_decision"] != runs["slice_decision"]
    disagree = runs[mask].copy()
    disagree["distance_to_theta_full"] = disagree["full_acc"] - disagree["theta"]
    disagree["distance_to_theta_slice"] = disagree["slice_acc"] - disagree["theta"]
    disagree["is_silent_mispromote"] = (
        (disagree["slice_decision"] == "promote")
        & (disagree["full_decision"] == "hold")
    )
    disagree["is_false_hold"] = (
        (disagree["slice_decision"] == "hold")
        & (disagree["full_decision"] == "promote")
    )
    return disagree.reset_index(drop=True)


def disagreement_distance_summary(disagree: pd.DataFrame) -> dict:
    """Summarize how close disagreement cases are to the full threshold."""
    if len(disagree) == 0:
        return {"n": 0}

    abs_dist = disagree["distance_to_theta_full"].abs()
    return {
        "n": int(len(disagree)),
        "median_abs_dist": float(abs_dist.median()),
        "mean_abs_dist": float(abs_dist.mean()),
        "frac_within_0.01": float((abs_dist < 0.01).mean()),
        "frac_within_0.02": float((abs_dist < 0.02).mean()),
        "frac_within_0.05": float((abs_dist < 0.05).mean()),
    }


def slice_composition_test(
    full_labels: np.ndarray,
    slice_labels: np.ndarray,
) -> dict:
    """Chi-square test for whether slice class composition matches full set."""
    full_counts = pd.Series(full_labels).value_counts().sort_index()
    slice_counts = (
        pd.Series(slice_labels).value_counts().reindex(full_counts.index).fillna(0)
    )

    expected = full_counts * (slice_counts.sum() / full_counts.sum())
    chi2, pvalue = stats.chisquare(slice_counts.to_numpy(), expected.to_numpy())

    return {
        "chi2": float(chi2),
        "pvalue": float(pvalue),
        "n_slice": int(slice_counts.sum()),
        "n_full": int(full_counts.sum()),
        "skew_l1": float(
            (
                slice_counts / slice_counts.sum()
                - full_counts / full_counts.sum()
            )
            .abs()
            .sum()
        ),
    }


def nested_vs_independent_report(
    runs: pd.DataFrame,
    nested: bool,
) -> pd.DataFrame:
    """Report disagreement patterns across slice fractions for each cycle.

    If slices at different fractions are nested, disagreement non-monotonicity
    has a different interpretation than if they are independent. This table
    records the observed pattern and stores the sampling regime in attrs.
    """
    missing = REQUIRED_DECISION_COLUMNS - set(runs.columns)
    if missing:
        raise KeyError(f"Missing required columns: {sorted(missing)}")

    out = []
    for cycle_id, group in runs.groupby("cycle_id"):
        full_decision = group["full_decision"].iloc[0]
        row = {"cycle_id": cycle_id, "full_decision": full_decision}
        for _, record in group.iterrows():
            fraction = record["slice_fraction"]
            tag = f"f{int(round(fraction * 100))}"
            row[f"{tag}_slice_acc"] = record["slice_acc"]
            row[f"{tag}_slice_dec"] = record["slice_decision"]
            row[f"{tag}_disagree"] = record["slice_decision"] != full_decision
        out.append(row)

    df = pd.DataFrame(out)
    df.attrs["nested"] = nested
    return df


def headline_disagreement_summary(runs: pd.DataFrame) -> pd.DataFrame:
    """Summarize agreement, silent mis-promote, and false-hold rates by slice."""
    missing = REQUIRED_DECISION_COLUMNS - set(runs.columns)
    if missing:
        raise KeyError(f"Missing required columns: {sorted(missing)}")

    rows = []
    for fraction, group in runs.groupby("slice_fraction"):
        n = len(group)
        agree = int((group["slice_decision"] == group["full_decision"]).sum())
        silent = int(
            (
                (group["slice_decision"] == "promote")
                & (group["full_decision"] == "hold")
            ).sum()
        )
        false_hold = int(
            (
                (group["slice_decision"] == "hold")
                & (group["full_decision"] == "promote")
            ).sum()
        )
        ci_agree = wilson(agree, n)
        ci_silent = wilson(silent, n)
        ci_false_hold = wilson(false_hold, n)

        rows.append(
            {
                "slice_fraction": fraction,
                "n": n,
                "agree": agree,
                "agree_rate": ci_agree.point,
                "agree_lo": ci_agree.lo,
                "agree_hi": ci_agree.hi,
                "silent": silent,
                "silent_rate": ci_silent.point,
                "silent_lo": ci_silent.lo,
                "silent_hi": ci_silent.hi,
                "false_hold": false_hold,
                "fh_rate": ci_false_hold.point,
                "fh_lo": ci_false_hold.lo,
                "fh_hi": ci_false_hold.hi,
            }
        )

    return pd.DataFrame(rows).sort_values("slice_fraction").reset_index(drop=True)


if __name__ == "__main__":
    from granular_table1 import _synth_runs

    runs = _synth_runs(n_per_cell=20, seed=7)
    disagreements = disagreement_records(runs)
    rate = len(disagreements) / len(runs) if len(runs) else 0.0
    print(
        f"=== {len(disagreements)} disagreement events out of "
        f"{len(runs)} ({rate:.1%}) ==="
    )
    if len(disagreements):
        cols = [
            "cycle_id",
            "slice_fraction",
            "full_acc",
            "slice_acc",
            "distance_to_theta_full",
            "is_silent_mispromote",
            "is_false_hold",
        ]
        print(
            disagreements[cols]
            .head(10)
            .to_string(index=False, float_format=lambda x: f"{x:.3f}")
        )
        print("\nDistance-to-threshold profile:")
        print(disagreement_distance_summary(disagreements))

    print("\n=== Headline per-slice-fraction summary ===")
    print(
        headline_disagreement_summary(runs).to_string(
            index=False, float_format=lambda x: f"{x:.3f}"
        )
    )
