import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.disagreement_forensics import (
    disagreement_distance_summary,
    disagreement_records,
    headline_disagreement_summary,
    nested_vs_independent_report,
    slice_composition_test,
)


def _runs_df():
    import pandas as pd

    return pd.DataFrame(
        [
            {
                "cycle_id": 1,
                "slice_fraction": 0.10,
                "full_acc": 0.90,
                "slice_acc": 0.88,
                "theta": 0.85,
                "full_decision": "promote",
                "slice_decision": "promote",
            },
            {
                "cycle_id": 1,
                "slice_fraction": 0.30,
                "full_acc": 0.90,
                "slice_acc": 0.82,
                "theta": 0.85,
                "full_decision": "promote",
                "slice_decision": "hold",
            },
            {
                "cycle_id": 2,
                "slice_fraction": 0.10,
                "full_acc": 0.84,
                "slice_acc": 0.86,
                "theta": 0.85,
                "full_decision": "hold",
                "slice_decision": "promote",
            },
            {
                "cycle_id": 2,
                "slice_fraction": 0.30,
                "full_acc": 0.84,
                "slice_acc": 0.83,
                "theta": 0.85,
                "full_decision": "hold",
                "slice_decision": "hold",
            },
        ]
    )


def test_disagreement_records_adds_threshold_distances_and_flags():
    disagreements = disagreement_records(_runs_df())

    assert len(disagreements) == 2
    assert disagreements["cycle_id"].tolist() == [1, 2]
    assert disagreements["distance_to_theta_full"].tolist() == pytest.approx([0.05, -0.01])
    assert disagreements["distance_to_theta_slice"].tolist() == pytest.approx([-0.03, 0.01])
    assert disagreements["is_false_hold"].tolist() == [True, False]
    assert disagreements["is_silent_mispromote"].tolist() == [False, True]


def test_disagreement_distance_summary_reports_boundary_profile():
    summary = disagreement_distance_summary(disagreement_records(_runs_df()))

    assert summary["n"] == 2
    assert summary["median_abs_dist"] == pytest.approx(0.03)
    assert summary["mean_abs_dist"] == pytest.approx(0.03)
    assert summary["frac_within_0.01"] == 0.0
    assert summary["frac_within_0.02"] == 0.5
    assert summary["frac_within_0.05"] == 0.5


def test_disagreement_distance_summary_handles_empty_input():
    empty = disagreement_records(_runs_df().iloc[[0, 3]])
    assert disagreement_distance_summary(empty) == {"n": 0}


def test_slice_composition_test_detects_class_skew():
    report = slice_composition_test(
        full_labels=np.array([0, 0, 1, 1]),
        slice_labels=np.array([0, 0]),
    )

    assert report["n_full"] == 4
    assert report["n_slice"] == 2
    assert report["chi2"] == pytest.approx(2.0)
    assert report["pvalue"] == pytest.approx(0.15729920705028105)
    assert report["skew_l1"] == pytest.approx(1.0)


def test_nested_vs_independent_report_records_fraction_patterns():
    report = nested_vs_independent_report(_runs_df(), nested=True)

    assert report.attrs["nested"] is True
    assert report["cycle_id"].tolist() == [1, 2]
    assert report["f10_disagree"].tolist() == [False, True]
    assert report["f30_disagree"].tolist() == [True, False]


def test_headline_disagreement_summary_adds_wilson_intervals_by_fraction():
    summary = headline_disagreement_summary(_runs_df())

    f10 = summary[summary["slice_fraction"] == 0.10].iloc[0]
    assert f10["n"] == 2
    assert f10["agree"] == 1
    assert f10["silent"] == 1
    assert f10["false_hold"] == 0
    assert f10["agree_rate"] == 0.5
    assert f10["silent_rate"] == 0.5
    assert f10["fh_rate"] == 0.0

    f30 = summary[summary["slice_fraction"] == 0.30].iloc[0]
    assert f30["agree"] == 1
    assert f30["silent"] == 0
    assert f30["false_hold"] == 1


def test_forensics_rejects_missing_columns():
    with pytest.raises(KeyError, match="Missing required columns"):
        disagreement_records(_runs_df().drop(columns=["theta"]))
