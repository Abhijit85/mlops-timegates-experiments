import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.granular_table1 import build_granular_table, to_latex


def _runs_df():
    import pandas as pd

    return pd.DataFrame(
        [
            {
                "cycle_id": 1,
                "tau_label": 0.25,
                "tau_train": 0.5,
                "slice_fraction": 0.10,
                "full_acc": 0.90,
                "slice_acc": 0.88,
                "theta": 0.85,
                "full_decision": "promote",
                "slice_decision": "promote",
            },
            {
                "cycle_id": 1,
                "tau_label": 0.25,
                "tau_train": 0.5,
                "slice_fraction": 0.30,
                "full_acc": 0.90,
                "slice_acc": 0.82,
                "theta": 0.85,
                "full_decision": "promote",
                "slice_decision": "hold",
            },
            {
                "cycle_id": 2,
                "tau_label": 0.25,
                "tau_train": 0.5,
                "slice_fraction": 0.10,
                "full_acc": 0.80,
                "slice_acc": 0.86,
                "theta": 0.85,
                "full_decision": "hold",
                "slice_decision": "promote",
            },
            {
                "cycle_id": 2,
                "tau_label": 0.25,
                "tau_train": 0.5,
                "slice_fraction": 0.30,
                "full_acc": 0.80,
                "slice_acc": 0.79,
                "theta": 0.85,
                "full_decision": "hold",
                "slice_decision": "hold",
            },
        ]
    )


def test_build_granular_table_counts_decision_outcomes():
    table = build_granular_table(_runs_df())
    row = table.iloc[0]

    assert row["tau_label"] == 0.25
    assert row["tau_train"] == 0.5
    assert row["n_runs"] == 2
    assert row["best_acc"] == 0.90
    assert row["mean_acc"] == pytest.approx(0.85)
    assert row["n_promote_full"] == 1
    assert row["n_hold_full"] == 1

    assert row["f10_n"] == 2
    assert row["f10_n_promote_partial"] == 2
    assert row["f10_n_disagree"] == 1
    assert row["f10_n_silent"] == 1
    assert row["f10_n_false_hold"] == 0
    assert row["f10_agree_pt"] == 0.5
    assert row["f10_silent_pt"] == 0.5

    assert row["f30_n_disagree"] == 1
    assert row["f30_n_silent"] == 0
    assert row["f30_n_false_hold"] == 1


def test_build_granular_table_rejects_missing_columns():
    with pytest.raises(KeyError, match="Missing required columns"):
        build_granular_table(_runs_df().drop(columns=["theta"]))


def test_to_latex_renders_decision_columns():
    latex = to_latex(build_granular_table(_runs_df()))
    assert "\\begin{tabular}" in latex
    assert "agree@10\\%" in latex
    assert "silent@30\\%" in latex
    assert "1/1" in latex
    assert "0.850 $\\pm$ 0.071" in latex
