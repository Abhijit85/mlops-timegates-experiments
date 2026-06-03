"""Fixed-budget exact binomial test baseline.

Evaluate exactly n examples. Test H_0: p <= theta against H_1: p > theta using
the exact one-sided binomial test. Promote iff p-value < alpha.

This is the no-frills baseline: no sequential stopping, no adaptive sample
size. It is useful as the floor that more sophisticated procedures should beat.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
from scipy import stats


Decision = Literal["promote", "hold"]


@dataclass(frozen=True)
class FixedBinomResult:
    decision: Decision
    n_used: int
    correct: int
    pvalue: float
    method: str = "fixed-binomial"


class FixedBudgetBinomial:
    def __init__(self, theta: float, alpha: float = 0.05):
        self.theta = theta
        self.alpha = alpha

    def decide(self, k: int, n: int) -> FixedBinomResult:
        pvalue = float(stats.binom.sf(k - 1, n, self.theta))
        decision: Decision = "promote" if pvalue < self.alpha else "hold"
        return FixedBinomResult(decision, n, k, pvalue)

    def decide_stream(self, correct: Sequence[int], n: int) -> FixedBinomResult:
        arr = np.asarray(correct, dtype=int)
        n = min(n, len(arr))
        k = int(arr[:n].sum())
        return self.decide(k, n)
