"""Sequential Probability Ratio Test for promotion decisions.

Sets up two simple hypotheses about model accuracy p:
    H_0: p = p_0, just below threshold
    H_1: p = p_1, just above threshold

For each evaluated example, accumulate the log-likelihood ratio. Accept H_1
(promote) when the LLR crosses A = log((1 - beta) / alpha); accept H_0 (hold)
when it crosses B = log(beta / (1 - alpha)); otherwise keep sampling. Wald's
bounds give type-I <= alpha and type-II <= beta in the limit, and are
conservative in finite samples.

For TIMEGATE, p_0 = theta - delta and p_1 = theta + delta, where delta is the
smallest decision-relevant deviation from the gate threshold.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Sequence

import numpy as np


Decision = Literal["promote", "hold", "abstain"]


@dataclass(frozen=True)
class SPRTResult:
    decision: Decision
    n_used: int
    correct: int
    llr: float
    method: str = "sprt"


class SPRT:
    def __init__(
        self,
        theta: float,
        delta: float = 0.02,
        alpha: float = 0.05,
        beta: float = 0.05,
    ):
        self.theta = theta
        self.p0 = max(1e-6, theta - delta)
        self.p1 = min(1 - 1e-6, theta + delta)
        if self.p1 <= self.p0:
            raise ValueError("Require p1 > p0; pick a smaller delta or check theta.")
        self.alpha = alpha
        self.beta = beta
        self.A = float(np.log((1 - beta) / alpha))
        self.B = float(np.log(beta / (1 - alpha)))
        self._lr_correct = float(np.log(self.p1 / self.p0))
        self._lr_wrong = float(np.log((1 - self.p1) / (1 - self.p0)))

    def decide_stream(
        self,
        correct: Sequence[int],
        max_n: Optional[int] = None,
    ) -> SPRTResult:
        arr = np.asarray(correct, dtype=int)
        if max_n is None:
            max_n = len(arr)
        max_n = min(max_n, len(arr))

        llr = 0.0
        k = 0
        for i in range(max_n):
            if arr[i]:
                llr += self._lr_correct
                k += 1
            else:
                llr += self._lr_wrong

            if llr >= self.A:
                return SPRTResult("promote", i + 1, k, llr)
            if llr <= self.B:
                return SPRTResult("hold", i + 1, k, llr)

        return SPRTResult("abstain", max_n, k, llr)
