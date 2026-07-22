import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.ppi_gate import PPIGate


def make_proxy_data(seed: int = 0, n: int = 2000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    scores = rng.beta(8, 2, size=n)
    correct = rng.binomial(1, scores)
    return correct.astype(int), np.ones(n, dtype=int), scores


def test_ppi_is_approximately_unbiased():
    preds, labels, scores = make_proxy_data(seed=1, n=3000)
    estimates = []
    for seed in range(40):
        result = PPIGate(theta=0.5, alpha=0.05).decide(preds, labels, scores, n=120, rng_seed=seed)
        estimates.append(result.estimate)

    assert abs(np.mean(estimates) - preds.mean()) < 0.05


def test_ppi_reduces_variance_with_informative_proxy():
    preds, labels, scores = make_proxy_data(seed=2, n=3000)
    ppi_estimates = []
    plain_estimates = []
    for seed in range(60):
        ppi_estimates.append(
            PPIGate(theta=0.5, alpha=0.05).decide(preds, labels, scores, n=100, rng_seed=seed).estimate
        )
        plain_estimates.append(
            PPIGate(theta=0.5, alpha=0.05, lambda_mode="zero").decide(
                preds, labels, scores, n=100, rng_seed=seed
            ).estimate
        )

    assert np.var(ppi_estimates) < np.var(plain_estimates)


def test_lambda_zero_recovers_slice_mean():
    preds, labels, scores = make_proxy_data(seed=3, n=1000)
    gate = PPIGate(theta=0.5, alpha=0.05, lambda_mode="zero")
    result = gate.decide(preds, labels, scores, n=80, rng_seed=7)

    rng = np.random.default_rng(7)
    idx = rng.choice(len(preds), size=80, replace=False)
    expected = float((preds[idx] == labels[idx]).mean())
    assert result.lambda_hat == 0.0
    assert abs(result.estimate - expected) < 1e-12


def test_ppi_promote_and_hold():
    promote_scores = np.full(500, 0.95)
    hold_scores = np.full(500, 0.15)
    promote = PPIGate(theta=0.8).decide(
        np.ones(500, dtype=int), np.ones(500, dtype=int), promote_scores, n=50, rng_seed=0
    )
    hold = PPIGate(theta=0.8).decide(
        np.zeros(500, dtype=int), np.ones(500, dtype=int), hold_scores, n=50, rng_seed=0
    )

    assert promote.decision == "promote"
    assert hold.decision == "hold"
