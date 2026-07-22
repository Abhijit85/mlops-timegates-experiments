import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.stratified_gate import StratifiedGate


def make_stratified_data(seed: int = 0, n: int = 1000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    scores = np.concatenate(
        [rng.beta(2, 8, size=n // 2), rng.beta(8, 2, size=n - n // 2)]
    )
    correct = rng.binomial(1, scores)
    return correct.astype(int), np.ones(n, dtype=int), scores


def test_stratified_is_approximately_unbiased():
    preds, labels, scores = make_stratified_data(seed=1, n=2000)
    estimates = []
    for seed in range(50):
        estimates.append(
            StratifiedGate(theta=0.5, allocation="neyman").decide(
                preds, labels, scores, budget=100, rng_seed=seed
            ).estimate
        )

    assert abs(np.mean(estimates) - preds.mean()) < 0.06


def test_stratified_respects_budget_and_allocations():
    preds, labels, scores = make_stratified_data(seed=2, n=1200)
    for allocation in ("proportional", "neyman"):
        result = StratifiedGate(theta=0.5, allocation=allocation).decide(
            preds, labels, scores, budget=90, rng_seed=0
        )
        assert result.n_used == 90
        assert result.allocation == allocation


def test_single_stratum_reduces_to_uniform_sampling():
    preds, labels, scores = make_stratified_data(seed=3, n=500)
    gate = StratifiedGate(theta=0.5, allocation="proportional", n_strata=1)
    result = gate.decide(preds, labels, scores, budget=50, rng_seed=9)

    rng = np.random.default_rng(9)
    idx = rng.choice(len(preds), size=50, replace=False)
    expected = float((preds[idx] == labels[idx]).mean())
    assert abs(result.estimate - expected) < 1e-12


def test_stratified_promote_and_hold():
    scores = np.linspace(0.1, 0.9, 500)
    promote = StratifiedGate(theta=0.7).decide(
        np.ones(500, dtype=int), np.ones(500, dtype=int), scores, budget=60, rng_seed=1
    )
    hold = StratifiedGate(theta=0.7).decide(
        np.zeros(500, dtype=int), np.ones(500, dtype=int), scores, budget=60, rng_seed=1
    )

    assert promote.decision == "promote"
    assert hold.decision == "hold"
