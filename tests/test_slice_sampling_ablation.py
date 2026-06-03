import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.slice_sampling_ablation import (
    SAMPLERS,
    Cycle,
    _synth_cycles_with_probs,
    run_ablation,
    s_class_stratified,
    s_uncertainty_weighted,
    summarize_ablation,
)


def _cycle() -> Cycle:
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, 2])
    predictions = np.array([0, 0, 1, 0, 1, 0, 1, 2, 1, 2])
    probs = np.full((10, 3), 0.1)
    probs[np.arange(10), predictions] = np.array([0.9, 0.8, 0.55, 0.9, 0.7, 0.6, 0.8, 0.95, 0.52, 0.9])
    probs = probs / probs.sum(axis=1, keepdims=True)
    return Cycle(cycle_id=7, predictions=predictions, labels=labels, probs=probs, theta=0.75)


def test_all_samplers_return_unique_requested_indices():
    cycle = _cycle()
    rng = np.random.default_rng(1)

    for sampler in SAMPLERS.values():
        idx = sampler(cycle.predictions, cycle.labels, cycle.probs, 4, rng)
        assert len(idx) == 4
        assert len(set(idx.tolist())) == 4
        assert idx.min() >= 0
        assert idx.max() < len(cycle.labels)


def test_class_stratified_handles_tiny_slices_without_negative_allocations():
    cycle = _cycle()
    idx = s_class_stratified(
        cycle.predictions, cycle.labels, cycle.probs, 1, np.random.default_rng(2)
    )

    assert len(idx) == 1


def test_uncertainty_weighted_falls_back_without_probabilities():
    cycle = _cycle()
    idx = s_uncertainty_weighted(
        cycle.predictions, cycle.labels, None, 3, np.random.default_rng(3)
    )

    assert len(idx) == 3


def test_run_ablation_independent_records_all_samplers():
    df = run_ablation([_cycle()], fractions=(0.2, 0.4), n_seeds=2, nested=False)

    assert len(df) == 1 * 2 * 2 * len(SAMPLERS)
    assert set(df["sampler"]) == set(SAMPLERS)
    assert set(df["nested"]) == {False}
    assert df["agree"].isin([0, 1]).all()
    assert df["silent_mp"].isin([0, 1]).all()


def test_run_ablation_nested_records_uniform_prefixes_only():
    df = run_ablation([_cycle()], fractions=(0.2, 0.4), n_seeds=2, nested=True)

    assert len(df) == 1 * 2 * 2
    assert set(df["sampler"]) == {"uniform"}
    assert set(df["nested"]) == {True}


def test_summarize_ablation_reports_wilson_columns():
    df = run_ablation([_cycle()], fractions=(0.2,), n_seeds=3, nested=False)
    summary = summarize_ablation(df)

    assert set(summary["sampler"]) == set(SAMPLERS)
    assert (summary["n"] == 3).all()
    assert summary["agree_pt"].between(0, 1).all()
    assert summary["silent_pt"].between(0, 1).all()
    assert "seed_std" in summary.columns


def test_synthetic_cycles_have_probabilities_with_expected_shape():
    cycles = _synth_cycles_with_probs(n=2, n_val=12, n_classes=3, seed=4)

    assert len(cycles) == 2
    assert cycles[0].probs.shape == (12, 3)
    assert np.allclose(cycles[0].probs.sum(axis=1), 1.0)
