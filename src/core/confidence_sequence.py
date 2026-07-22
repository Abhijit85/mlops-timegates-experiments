"""Anytime-valid confidence sequences for Bernoulli promotion decisions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
from scipy import optimize, special


Decision = Literal["promote", "hold"]


@dataclass(frozen=True)
class ConfSeqResult:
    decision: Decision
    n_used: int
    correct: int
    lo: float
    hi: float
    method: str = "conf-seq"


class ConfSeqGate:
    r"""Beta-mixture confidence sequence with optional stopping validity.

    For each candidate Bernoulli mean p, invert the beta-binomial mixture
    martingale

        M_t(p) = integral q^k (1-q)^(t-k) dPi(q) / (p^k (1-p)^(t-k))

    using Ville's inequality. The confidence set is

        C_t = {p in [0,1] : log M_t(p) < log(1 / alpha)}.

    This yields time-uniform coverage under optional stopping.
    """

    def __init__(
        self,
        theta: float,
        alpha: float = 0.05,
        prior_a: float = 0.5,
        prior_b: float | None = None,
        grid_size: int = 4001,
    ):
        self.theta = theta
        self.alpha = alpha
        self.prior_a = prior_a
        self.prior_b = prior_a if prior_b is None else prior_b
        self.grid_size = grid_size
        self._eps = 1e-9
        self._grid = np.linspace(self._eps, 1.0 - self._eps, grid_size)
        self._log_grid = np.log(self._grid)
        self._log_one_minus_grid = np.log1p(-self._grid)
        self._log_threshold = float(np.log(1.0 / alpha))
        self._log_beta_prior = float(special.betaln(self.prior_a, self.prior_b))

    def _log_capital(self, p: np.ndarray | float, k: int, n: int) -> np.ndarray | float:
        p = np.asarray(p)
        log_mix = (
            special.betaln(self.prior_a + k, self.prior_b + n - k)
            - self._log_beta_prior
        )
        if p.ndim == 1 and p.shape == self._grid.shape and np.array_equal(p, self._grid):
            log_null = k * self._log_grid + (n - k) * self._log_one_minus_grid
        else:
            log_null = k * np.log(p) + (n - k) * np.log1p(-p)
        return log_mix - log_null

    def _interval(self, k: int, n: int) -> tuple[float, float]:
        if n == 0:
            return 0.0, 1.0

        log_capital = self._log_capital(self._grid, k, n)
        valid = log_capital < self._log_threshold
        if not np.any(valid):
            return 0.0, 1.0

        valid_idx = np.flatnonzero(valid)
        lo_idx = int(valid_idx[0])
        hi_idx = int(valid_idx[-1])

        lo = 0.0 if lo_idx == 0 else float(self._grid[lo_idx - 1])
        hi = 1.0 if hi_idx == len(self._grid) - 1 else float(self._grid[hi_idx + 1])

        if 0 < lo_idx < len(self._grid):
            left = float(self._grid[lo_idx - 1])
            right = float(self._grid[lo_idx])
            f_left = float(self._log_capital(left, k, n) - self._log_threshold)
            f_right = float(self._log_capital(right, k, n) - self._log_threshold)
            if f_left >= 0.0 and f_right <= 0.0:
                lo = float(
                    optimize.brentq(
                        lambda p: float(self._log_capital(p, k, n) - self._log_threshold),
                        left,
                        right,
                    )
                )

        if 0 <= hi_idx < len(self._grid) - 1:
            left = float(self._grid[hi_idx])
            right = float(self._grid[hi_idx + 1])
            f_left = float(self._log_capital(left, k, n) - self._log_threshold)
            f_right = float(self._log_capital(right, k, n) - self._log_threshold)
            if f_left <= 0.0 and f_right >= 0.0:
                hi = float(
                    optimize.brentq(
                        lambda p: float(self._log_capital(p, k, n) - self._log_threshold),
                        left,
                        right,
                    )
                )

        return float(max(0.0, lo)), float(min(1.0, hi))

    def decide_stream(
        self,
        correct: Sequence[int],
        min_n: int = 30,
        max_n: int | None = None,
    ) -> ConfSeqResult:
        arr = np.asarray(correct, dtype=int)
        if max_n is None:
            max_n = len(arr)
        max_n = min(max_n, len(arr))
        min_n = min(min_n, max_n)

        k = 0
        lo, hi = 0.0, 1.0
        for i in range(max_n):
            if arr[i]:
                k += 1
            n = i + 1
            if n < min_n:
                continue

            lo, hi = self._interval(k, n)
            if lo > self.theta:
                return ConfSeqResult("promote", n, k, lo, hi)
            if hi < self.theta:
                return ConfSeqResult("hold", n, k, lo, hi)

        if max_n == 0:
            return ConfSeqResult("hold", 0, 0, lo, hi)

        lo, hi = self._interval(k, max_n)
        decision: Decision = "promote" if (k / max_n) >= self.theta else "hold"
        return ConfSeqResult(decision, max_n, k, lo, hi)
