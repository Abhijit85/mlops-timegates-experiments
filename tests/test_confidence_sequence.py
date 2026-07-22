import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.confidence_sequence import ConfSeqGate


def test_confseq_promotes_on_strong_stream():
    correct = np.ones(200, dtype=int)
    result = ConfSeqGate(theta=0.8, alpha=0.05).decide_stream(correct, min_n=20)

    assert result.decision == "promote"
    assert result.lo > 0.8
    assert result.n_used <= 200


def test_confseq_holds_on_weak_stream():
    correct = np.zeros(200, dtype=int)
    result = ConfSeqGate(theta=0.2, alpha=0.05).decide_stream(correct, min_n=20)

    assert result.decision == "hold"
    assert result.hi < 0.2
    assert result.n_used <= 200


def test_confseq_falls_back_at_max_n():
    correct = np.tile([1, 0], 50)
    result = ConfSeqGate(theta=0.5, alpha=0.05).decide_stream(correct, min_n=20, max_n=30)

    assert result.n_used == 30
    assert result.decision in {"promote", "hold"}


def test_confseq_interval_contains_slice_mean_when_not_empty():
    gate = ConfSeqGate(theta=0.5, alpha=0.05)
    k, n = 37, 50
    lo, hi = gate._interval(k, n)

    assert lo <= (k / n) <= hi


def test_confseq_empirical_anytime_coverage():
    rng = np.random.default_rng(0)
    gate = ConfSeqGate(theta=0.5, alpha=0.05)
    violations = 0
    trials = 200
    p = 0.7
    for _ in range(trials):
        correct = rng.binomial(1, p, size=200)
        escaped = False
        k = 0
        for i, bit in enumerate(correct, start=1):
            k += int(bit)
            lo, hi = gate._interval(k, i)
            if p < lo or p > hi:
                escaped = True
                break
        violations += int(escaped)

    assert violations / trials <= 0.08
