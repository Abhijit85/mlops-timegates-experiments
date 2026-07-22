import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.baseline_comparison import (
    Timegate,
    _synth_cycles,
    decide_full,
    pareto_sweep,
    run_all_gates,
    summarize,
)


def test_decide_full_thresholds_accuracy():
    cycle = _synth_cycles(n_cycles=1, n_val=10, theta=0.8, seed=3)[0]
    assert decide_full(cycle["predictions"], cycle["labels"], 0.8) in {"promote", "hold"}


def test_timegate_uses_fixed_fraction_and_seeded_slice():
    cycle = _synth_cycles(n_cycles=1, n_val=100, theta=0.8, seed=1)[0]
    result = Timegate(theta=0.8, fraction=0.10, rng_seed=7).decide(
        cycle["predictions"], cycle["labels"]
    )

    assert result.n_used == 10
    assert 0 <= result.correct <= 10
    assert result.decision in {"promote", "hold"}
    assert result.method == "timegate"


def test_run_all_gates_returns_one_row_per_cycle_and_method():
    cycles = _synth_cycles(n_cycles=3, n_val=80, theta=0.85, seed=2)
    df = run_all_gates(cycles, fraction=0.10, width_target=0.50)

    assert len(df) == 21
    assert set(df["method"]) == {
        "timegate",
        "ci-wilson",
        "ci-cp",
        "ci-width",
        "sprt",
        "conf-seq",
        "fixed-binom",
    }
    assert set(df["decision"]).issubset({"promote", "hold", "abstain"})
    assert df["n_used"].min() >= 1
    assert (df["n_used"] <= df["n_total"]).all()


def test_summarize_reports_cost_and_risk_by_method():
    df = run_all_gates(_synth_cycles(n_cycles=4, n_val=100, theta=0.85, seed=4))
    summary = summarize(df)

    assert set(summary["method"]) == set(df["method"])
    assert (summary["n_cycles"] == 4).all()
    assert summary["agreement_pt"].between(0, 1).all()
    assert summary["silent_mispromote_pt"].between(0, 1).all()
    assert summary["false_hold_pt"].between(0, 1).all()


def test_pareto_sweep_labels_knobs():
    pareto = pareto_sweep(_synth_cycles(n_cycles=2, n_val=60, theta=0.85, seed=5))

    assert {"fraction", "alpha"} == set(pareto["knob_kind"])
    assert {"timegate", "fixed-binom"}.issubset(set(pareto["method"]))
    assert {"ci-wilson", "ci-cp", "ci-width", "sprt", "conf-seq"}.issubset(set(pareto["method"]))
    assert pareto["fraction_of_full_mean"].between(0, 1).all()


def test_run_all_gates_includes_proxy_methods_when_scores_exist():
    cycles = _synth_cycles(n_cycles=2, n_val=80, theta=0.85, seed=2, include_scores=True)
    df = run_all_gates(cycles, fraction=0.10, width_target=0.50)

    assert {"ppi++", "stratified", "conf-seq"}.issubset(set(df["method"]))


def test_summarize_empty_input_returns_empty_table():
    import pandas as pd

    assert summarize(pd.DataFrame(columns=["method"])).empty
