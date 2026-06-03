"""Confidence-interval gate baselines for promotion decisions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np

from .binomial_intervals import Interval, clopper_pearson, wilson


Decision = Literal["promote", "hold"]
IntervalMethod = Literal["wilson", "clopper-pearson"]


@dataclass(frozen=True)
class CIGateResult:
    decision: Decision
    n_used: int
    correct: int
    ci: Interval
    method: str


class CIGate:
    """Sequential CI gate.

    After at least min_n examples, promote once the lower CI bound exceeds
    theta and hold once the upper CI bound is below theta. If neither condition
    is met by max_n, fall back to thresholding the observed point estimate.
    """

    def __init__(
        self,
        theta: float,
        alpha: float = 0.05,
        method: IntervalMethod = "wilson",
    ):
        if method not in {"wilson", "clopper-pearson"}:
            raise ValueError(f"Unsupported CI method: {method}")
        self.theta = theta
        self.alpha = alpha
        self.method = method

    def _interval(self, k: int, n: int) -> Interval:
        if self.method == "wilson":
            return wilson(k, n, self.alpha)
        return clopper_pearson(k, n, self.alpha)

    def decide_stream(
        self,
        correct: Sequence[int],
        min_n: int = 30,
        max_n: int | None = None,
    ) -> CIGateResult:
        arr = np.asarray(correct, dtype=int)
        if max_n is None:
            max_n = len(arr)
        max_n = min(max_n, len(arr))
        min_n = min(min_n, max_n)

        k = 0
        last_ci = self._interval(0, 0)
        for i in range(max_n):
            if arr[i]:
                k += 1
            n = i + 1
            if n < min_n:
                continue

            last_ci = self._interval(k, n)
            if last_ci.lo > self.theta:
                return CIGateResult("promote", n, k, last_ci, f"ci-{self.method}")
            if last_ci.hi < self.theta:
                return CIGateResult("hold", n, k, last_ci, f"ci-{self.method}")

        if max_n == 0:
            return CIGateResult("hold", 0, 0, last_ci, f"ci-{self.method}")

        last_ci = self._interval(k, max_n)
        decision: Decision = "promote" if last_ci.point >= self.theta else "hold"
        return CIGateResult(decision, max_n, k, last_ci, f"ci-{self.method}")


class CIWidthStoppingGate:
    """Stop when CI width is small enough, then threshold the point estimate."""

    def __init__(
        self,
        theta: float,
        target_width: float = 0.05,
        alpha: float = 0.05,
        method: IntervalMethod = "wilson",
        min_n: int = 30,
    ):
        self.theta = theta
        self.target_width = target_width
        self.alpha = alpha
        self.method = method
        self.min_n = min_n
        self._ci_gate = CIGate(theta=theta, alpha=alpha, method=method)

    def decide_stream(
        self,
        correct: Sequence[int],
        max_n: int | None = None,
    ) -> CIGateResult:
        arr = np.asarray(correct, dtype=int)
        if max_n is None:
            max_n = len(arr)
        max_n = min(max_n, len(arr))
        min_n = min(self.min_n, max_n)

        k = 0
        last_ci = self._ci_gate._interval(0, 0)
        for i in range(max_n):
            if arr[i]:
                k += 1
            n = i + 1
            if n < min_n:
                continue

            last_ci = self._ci_gate._interval(k, n)
            if (last_ci.hi - last_ci.lo) <= self.target_width:
                decision: Decision = "promote" if last_ci.point >= self.theta else "hold"
                return CIGateResult(decision, n, k, last_ci, "ci-width")

        if max_n == 0:
            return CIGateResult("hold", 0, 0, last_ci, "ci-width")

        last_ci = self._ci_gate._interval(k, max_n)
        decision: Decision = "promote" if last_ci.point >= self.theta else "hold"
        return CIGateResult(decision, max_n, k, last_ci, "ci-width")
