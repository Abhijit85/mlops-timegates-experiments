#!/usr/bin/env python3
"""Rebuild Table 1 with one row per (tau_label, tau_train) cell.

The reviewer's Q4 said the current Table 1 is too coarse for a paper whose
main contribution is about promotion decisions. This module produces a
decision-centric replacement: for every (tau_label, tau_train) cell, report
not only the accuracy summary but also the number of promotes, holds, and
disagreements at several slice fractions, each with a Wilson CI.

Expected input is a DataFrame with one row per (cycle, slice_fraction)
evaluation and these columns:
    cycle_id, tau_label, tau_train, slice_fraction, full_acc, slice_acc,
    theta, full_decision, slice_decision

The script does not run any models; it is pure reanalysis on logs the existing
pipeline already produces or can be augmented to emit.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from core.binomial_intervals import wilson  # noqa: E402


SLICE_FRACTIONS_DEFAULT = (0.10, 0.30)
REQUIRED_COLUMNS = {
    "cycle_id",
    "tau_label",
    "tau_train",
    "slice_fraction",
    "full_acc",
    "slice_acc",
    "theta",
    "full_decision",
    "slice_decision",
}


def build_granular_table(
    runs: pd.DataFrame,
    slice_fractions: Iterable[float] = SLICE_FRACTIONS_DEFAULT,
) -> pd.DataFrame:
    """Aggregate promotion-decision metrics by (tau_label, tau_train)."""
    missing = REQUIRED_COLUMNS - set(runs.columns)
    if missing:
        raise KeyError(f"Missing required columns: {sorted(missing)}")

    rows = []
    for (tau_label, tau_train), group in runs.groupby(["tau_label", "tau_train"]):
        cycles_in_cell = group["cycle_id"].unique()
        n_runs = len(cycles_in_cell)

        per_cycle = group.drop_duplicates("cycle_id")
        accs = per_cycle["full_acc"].to_numpy(dtype=float)

        row = {
            "tau_label": tau_label,
            "tau_train": tau_train,
            "n_runs": n_runs,
            "best_acc": float(accs.max()) if n_runs else float("nan"),
            "mean_acc": float(accs.mean()) if n_runs else float("nan"),
            "std_acc": float(accs.std(ddof=1)) if n_runs > 1 else 0.0,
            "n_promote_full": int((per_cycle["full_decision"] == "promote").sum()),
            "n_hold_full": int((per_cycle["full_decision"] == "hold").sum()),
        }

        for fraction in slice_fractions:
            sub = group[np.isclose(group["slice_fraction"], fraction)]
            n = len(sub)
            n_promote_partial = int((sub["slice_decision"] == "promote").sum())
            n_disagree = int((sub["slice_decision"] != sub["full_decision"]).sum())
            n_silent = int(
                (
                    (sub["slice_decision"] == "promote")
                    & (sub["full_decision"] == "hold")
                ).sum()
            )
            n_false_hold = int(
                (
                    (sub["slice_decision"] == "hold")
                    & (sub["full_decision"] == "promote")
                ).sum()
            )

            agree_ci = wilson(n - n_disagree, n) if n else wilson(0, 0)
            silent_ci = wilson(n_silent, n) if n else wilson(0, 0)

            tag = f"f{int(round(fraction * 100))}"
            row.update(
                {
                    f"{tag}_n": n,
                    f"{tag}_n_promote_partial": n_promote_partial,
                    f"{tag}_n_disagree": n_disagree,
                    f"{tag}_n_silent": n_silent,
                    f"{tag}_n_false_hold": n_false_hold,
                    f"{tag}_agree_pt": agree_ci.point,
                    f"{tag}_agree_lo": agree_ci.lo,
                    f"{tag}_agree_hi": agree_ci.hi,
                    f"{tag}_silent_pt": silent_ci.point,
                    f"{tag}_silent_lo": silent_ci.lo,
                    f"{tag}_silent_hi": silent_ci.hi,
                }
            )

        rows.append(row)

    return (
        pd.DataFrame(rows)
        .sort_values(["tau_label", "tau_train"])
        .reset_index(drop=True)
    )


def to_latex(
    table: pd.DataFrame,
    slice_fractions: Iterable[float] = SLICE_FRACTIONS_DEFAULT,
) -> str:
    """Render the granular table as booktabs-style LaTeX."""
    slice_fractions = tuple(slice_fractions)

    def cell_acc(row: pd.Series) -> str:
        return f"{row['mean_acc']:.3f} $\\pm$ {row['std_acc']:.3f}"

    def cell_agree(row: pd.Series, tag: str) -> str:
        return (
            f"{row[f'{tag}_agree_pt']:.3f} "
            f"[{row[f'{tag}_agree_lo']:.3f}, {row[f'{tag}_agree_hi']:.3f}]"
        )

    def cell_silent(row: pd.Series, tag: str) -> str:
        return (
            f"{row[f'{tag}_silent_pt']:.3f} "
            f"[{row[f'{tag}_silent_lo']:.3f}, {row[f'{tag}_silent_hi']:.3f}]"
        )

    header = (
        "\\begin{tabular}{cc|c|cc|"
        + "cc|" * len(slice_fractions)
        + "}\n\\toprule\n"
        + "$\\tau_{\\text{label}}$ & $\\tau_{\\text{train}}$ & $n$ & "
        + "mean acc & promote/hold"
    )
    for fraction in slice_fractions:
        pct = int(round(fraction * 100))
        header += f" & agree@{pct}\\% & silent@{pct}\\%"
    header += " \\\\\n\\midrule\n"

    lines = [header]
    for _, row in table.iterrows():
        line = (
            f"{row['tau_label']} & {row['tau_train']} & {int(row['n_runs'])} & "
            f"{cell_acc(row)} & "
            f"{int(row['n_promote_full'])}/{int(row['n_hold_full'])}"
        )
        for fraction in slice_fractions:
            tag = f"f{int(round(fraction * 100))}"
            line += f" & {cell_agree(row, tag)} & {cell_silent(row, tag)}"
        line += " \\\\"
        lines.append(line)

    lines.append("\\bottomrule\n\\end{tabular}\n")
    return "\n".join(lines)


def _synth_runs(n_per_cell: int = 6, seed: int = 0) -> pd.DataFrame:
    """Synthesize runs at the same grid the paper uses, for smoke testing."""
    rng = np.random.default_rng(seed)
    rows = []
    cycle_id = 0
    for tau_label in [0.25, 0.5, 1.0]:
        for tau_train in [0.25, 0.5, 1.0]:
            for _ in range(n_per_cell):
                full_acc = 0.88 + 0.04 * tau_label + 0.02 * tau_train
                full_acc += rng.normal(0, 0.015)
                full_acc = float(np.clip(full_acc, 0.6, 0.99))
                theta = 0.85
                full_decision = "promote" if full_acc >= theta else "hold"
                for fraction in [0.10, 0.30]:
                    slice_acc = full_acc + rng.normal(0, 0.02 / np.sqrt(fraction / 0.10))
                    slice_acc = float(np.clip(slice_acc, 0.0, 1.0))
                    slice_decision = "promote" if slice_acc >= theta else "hold"
                    rows.append(
                        {
                            "cycle_id": cycle_id,
                            "tau_label": tau_label,
                            "tau_train": tau_train,
                            "slice_fraction": fraction,
                            "full_acc": full_acc,
                            "slice_acc": slice_acc,
                            "theta": theta,
                            "full_decision": full_decision,
                            "slice_decision": slice_decision,
                        }
                    )
                cycle_id += 1
    return pd.DataFrame(rows)


if __name__ == "__main__":
    runs = _synth_runs()
    table = build_granular_table(runs)
    print("=== Granular Table 1 (synthetic) ===")
    cols = [
        "tau_label",
        "tau_train",
        "n_runs",
        "mean_acc",
        "std_acc",
        "n_promote_full",
        "n_hold_full",
        "f10_n_disagree",
        "f10_agree_pt",
        "f10_agree_lo",
        "f10_agree_hi",
        "f30_n_disagree",
        "f30_agree_pt",
        "f30_agree_lo",
        "f30_agree_hi",
    ]
    print(table[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n=== LaTeX output (first 800 chars) ===")
    print(to_latex(table)[:800])
