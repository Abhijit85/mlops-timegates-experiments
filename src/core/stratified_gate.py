"""Stratified fixed-budget promotion gate using a confidence proxy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import stats


Decision = Literal["promote", "hold"]
Allocation = Literal["proportional", "neyman"]


@dataclass(frozen=True)
class StratifiedResult:
    decision: Decision
    n_used: int
    estimate: float
    lo: float
    hi: float
    allocation: str
    method: str = "stratified"


class StratifiedGate:
    def __init__(
        self,
        theta: float,
        alpha: float = 0.05,
        n_strata: int = 5,
        allocation: Allocation = "neyman",
    ):
        self.theta = theta
        self.alpha = alpha
        self.n_strata = n_strata
        self.allocation = allocation

    def _strata(self, scores: np.ndarray) -> list[np.ndarray]:
        if self.n_strata <= 1:
            return [np.arange(len(scores))]
        quantiles = np.linspace(0.0, 1.0, self.n_strata + 1)
        bounds = np.quantile(scores, quantiles)
        bounds[0] = -np.inf
        bounds[-1] = np.inf
        out = []
        for i in range(self.n_strata):
            left = bounds[i]
            right = bounds[i + 1]
            if i < self.n_strata - 1:
                mask = (scores >= left) & (scores < right)
            else:
                mask = (scores >= left) & (scores <= right)
            idx = np.flatnonzero(mask)
            if len(idx):
                out.append(idx)
        return out

    def _allocate(self, scores: np.ndarray, strata: list[np.ndarray], budget: int) -> np.ndarray:
        sizes = np.asarray([len(idx) for idx in strata], dtype=float)
        weights = sizes / sizes.sum()

        if self.allocation == "proportional":
            target = budget * weights
        elif self.allocation == "neyman":
            proxy_sd = np.asarray(
                [
                    max(np.sqrt(np.clip(scores[idx].mean() * (1.0 - scores[idx].mean()), 0.0, 1.0)), 1e-6)
                    for idx in strata
                ]
            )
            target = budget * weights * proxy_sd
            total = target.sum()
            target = budget * weights if total <= 0 else budget * target / total
        else:
            raise ValueError(f"Unsupported allocation: {self.allocation}")

        base = np.floor(target).astype(int)
        for i in range(len(base)):
            if sizes[i] > 0 and budget > len(base) and base[i] == 0:
                base[i] = 1
        base = np.minimum(base, sizes.astype(int))

        remaining = budget - int(base.sum())
        remainders = target - np.floor(target)
        order = np.argsort(-remainders)
        for i in order:
            if remaining <= 0:
                break
            if base[i] < sizes[i]:
                base[i] += 1
                remaining -= 1

        while remaining > 0:
            updated = False
            for i in range(len(base)):
                if remaining <= 0:
                    break
                if base[i] < sizes[i]:
                    base[i] += 1
                    remaining -= 1
                    updated = True
            if not updated:
                break
        return base

    def decide(
        self,
        predictions: np.ndarray,
        labels: np.ndarray,
        scores: np.ndarray,
        budget: int,
        rng_seed: int = 0,
    ) -> StratifiedResult:
        predictions = np.asarray(predictions)
        labels = np.asarray(labels)
        scores = np.asarray(scores, dtype=float)
        n_total = len(predictions)
        if len(labels) != n_total or len(scores) != n_total:
            raise ValueError("predictions, labels, and scores must have the same length")

        budget = min(max(1, int(budget)), n_total)
        strata = self._strata(scores)
        alloc = self._allocate(scores, strata, budget)
        rng = np.random.default_rng(rng_seed)

        weights = np.asarray([len(idx) / n_total for idx in strata], dtype=float)
        stratum_means = []
        var_terms = []
        n_used = 0
        for weight, idx, n_h in zip(weights, strata, alloc):
            n_h = min(int(n_h), len(idx))
            if n_h <= 0:
                stratum_means.append(0.0)
                var_terms.append(0.0)
                continue

            chosen = rng.choice(idx, size=n_h, replace=False)
            y = (predictions[chosen] == labels[chosen]).astype(float)
            mean_h = float(y.mean())
            stratum_means.append(mean_h)
            n_used += n_h

            if n_h > 1 and n_h < len(idx):
                s2 = float(np.var(y, ddof=1))
                fpc = 1.0 - (n_h / len(idx))
                var_terms.append((weight**2) * fpc * s2 / n_h)
            else:
                var_terms.append(0.0)

        estimate = float(np.clip(np.dot(weights, np.asarray(stratum_means)), 0.0, 1.0))
        stderr = float(np.sqrt(max(np.sum(var_terms), 0.0)))
        z = float(stats.norm.ppf(1 - self.alpha / 2))
        lo = float(np.clip(estimate - z * stderr, 0.0, 1.0))
        hi = float(np.clip(estimate + z * stderr, 0.0, 1.0))
        decision: Decision = "promote" if estimate >= self.theta else "hold"
        return StratifiedResult(decision, n_used, estimate, lo, hi, self.allocation)
