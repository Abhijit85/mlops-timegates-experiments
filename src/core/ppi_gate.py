"""Prediction-powered inference gates for fixed-budget promotion decisions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import stats


Decision = Literal["promote", "hold"]


@dataclass(frozen=True)
class PPIResult:
    decision: Decision
    n_used: int
    estimate: float
    lo: float
    hi: float
    lambda_hat: float
    method: str = "ppi++"


class PPIGate:
    """PPI gate using a proxy score on the full pool plus a labeled slice."""

    def __init__(self, theta: float, alpha: float = 0.05, lambda_mode: str = "power-tuned"):
        self.theta = theta
        self.alpha = alpha
        self.lambda_mode = lambda_mode

    def _lambda_hat(self, y: np.ndarray, score: np.ndarray) -> float:
        if self.lambda_mode in {"off", "zero"}:
            return 0.0
        if self.lambda_mode not in {"power-tuned", "ppi++"}:
            raise ValueError(f"Unsupported lambda mode: {self.lambda_mode}")

        var_score = float(np.var(score, ddof=0))
        if var_score <= 1e-12:
            return 0.0
        cov = float(np.mean((y - y.mean()) * (score - score.mean())))
        return cov / var_score

    def decide(
        self,
        predictions: np.ndarray,
        labels: np.ndarray,
        scores: np.ndarray,
        n: int,
        rng_seed: int = 0,
    ) -> PPIResult:
        predictions = np.asarray(predictions)
        labels = np.asarray(labels)
        scores = np.asarray(scores, dtype=float)
        n_total = len(predictions)
        if len(labels) != n_total or len(scores) != n_total:
            raise ValueError("predictions, labels, and scores must have the same length")

        n = min(max(1, int(n)), n_total)
        rng = np.random.default_rng(rng_seed)
        idx = rng.choice(n_total, size=n, replace=False)

        y = (predictions[idx] == labels[idx]).astype(float)
        proxy_slice = scores[idx]
        lambda_hat = self._lambda_hat(y, proxy_slice)

        estimate = float(lambda_hat * scores.mean() + np.mean(y - lambda_hat * proxy_slice))
        estimate = float(np.clip(estimate, 0.0, 1.0))

        residual = y - lambda_hat * proxy_slice
        if n > 1:
            stderr = float(np.std(residual, ddof=1) / np.sqrt(n))
        else:
            stderr = float(np.sqrt(max(estimate * (1.0 - estimate), 0.0)))
        z = float(stats.norm.ppf(1 - self.alpha / 2))
        lo = float(np.clip(estimate - z * stderr, 0.0, 1.0))
        hi = float(np.clip(estimate + z * stderr, 0.0, 1.0))
        decision: Decision = "promote" if estimate >= self.theta else "hold"
        return PPIResult(decision, n, estimate, lo, hi, float(lambda_hat))
