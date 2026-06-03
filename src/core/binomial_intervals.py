"""Binomial confidence intervals for agreement, accuracy, and promotion rates.

Used throughout the revision wherever the paper currently reports a point
estimate. The canonical example is 35/36 agreement on SST-2 calibration.

Wilson is the default recommendation because it has good small-sample behavior
and is not pathological at 0/1. Clopper-Pearson is provided for appendix
calculations where exact coverage matters.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class Interval:
    point: float
    lo: float
    hi: float
    n: int
    method: str

    def fmt(self, digits: int = 3) -> str:
        return f"{self.point:.{digits}f} [{self.lo:.{digits}f}, {self.hi:.{digits}f}]"


def wilson(k: int, n: int, alpha: float = 0.05) -> Interval:
    if n == 0:
        return Interval(float("nan"), 0.0, 1.0, 0, "wilson")
    z = stats.norm.ppf(1 - alpha / 2)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    lo = 0.0 if k == 0 else max(0.0, center - half)
    hi = 1.0 if k == n else min(1.0, center + half)
    return Interval(p, float(lo), float(hi), n, "wilson")


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> Interval:
    if n == 0:
        return Interval(float("nan"), 0.0, 1.0, 0, "clopper-pearson")
    lo = 0.0 if k == 0 else stats.beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - alpha / 2, k + 1, n - k)
    return Interval(k / n, float(lo), float(hi), n, "clopper-pearson")


def agresti_coull(k: int, n: int, alpha: float = 0.05) -> Interval:
    """Often a good compromise between Wilson and CP for small n."""
    if n == 0:
        return Interval(float("nan"), 0.0, 1.0, 0, "agresti-coull")
    z = stats.norm.ppf(1 - alpha / 2)
    n_t = n + z * z
    p_t = (k + z * z / 2) / n_t
    half = z * np.sqrt(p_t * (1 - p_t) / n_t)
    lo = 0.0 if k == 0 else max(0.0, p_t - half)
    hi = 1.0 if k == n else min(1.0, p_t + half)
    return Interval(k / n, float(lo), float(hi), n, "agresti-coull")


def sst2_calibration_example() -> None:
    """Print confidence intervals for the headline 35/36 SST-2 result."""
    iv = wilson(35, 36)
    print(f"35/36 Wilson 95% CI:    {iv.fmt()}")
    iv = clopper_pearson(35, 36)
    print(f"35/36 Clopper-Pearson:  {iv.fmt()}")

    # Minimum N such that Wilson lower bound on k = round(0.972 * N) exceeds
    # 0.95, assuming the observed rate remains the same.
    target = 0.95
    rate = 35 / 36
    for n in range(36, 2000):
        k = int(round(rate * n))
        if wilson(k, n).lo >= target:
            print(f"Need N >= {n} at observed rate {rate:.3f} to certify mu >= {target}")
            break


if __name__ == "__main__":
    sst2_calibration_example()
