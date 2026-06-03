#!/usr/bin/env python3
"""Slice sampling ablation for Reviewer Q6/Q7.

Compare five sampling strategies on a fixed pool of predictions, labels, and
optional probabilities per cycle:

* uniform random;
* class-stratified, proportional to full-set class frequencies;
* prediction-stratified, proportional to predicted-class frequencies;
* uncertainty-weighted, proportional to 1 - max softmax;
* balanced, equal per class where possible.

Each strategy is evaluated at the same slice fractions. The nested mode uses
prefixes of a single uniform permutation per seed, which isolates nested-vs-
independent draw effects without pretending stratified prefixes are equivalent.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from core.binomial_intervals import wilson  # noqa: E402


SamplerFn = Callable[
    [np.ndarray, np.ndarray, np.ndarray | None, int, np.random.Generator],
    np.ndarray,
]


def _seed(cycle_id: int, seed: int) -> int:
    return int(np.random.SeedSequence([int(cycle_id), int(seed)]).generate_state(1)[0])


def _proportional_counts(counts: np.ndarray, n: int) -> np.ndarray:
    if n <= 0:
        return np.zeros_like(counts, dtype=int)
    raw = counts / counts.sum() * n
    base = np.floor(raw).astype(int)
    remainder = n - int(base.sum())
    if remainder > 0:
        order = np.argsort(raw - base)[::-1]
        base[order[:remainder]] += 1
    return np.minimum(base, counts)


def s_uniform(preds, labels, probs, n, rng):
    return rng.choice(len(labels), size=n, replace=False)


def s_class_stratified(preds, labels, probs, n, rng):
    classes, counts = np.unique(labels, return_counts=True)
    n_per_class = _proportional_counts(counts, n)
    idx = []
    for cls, n_cls in zip(classes, n_per_class):
        if n_cls <= 0:
            continue
        pool = np.where(labels == cls)[0]
        idx.extend(rng.choice(pool, size=int(n_cls), replace=False))

    if len(idx) < n:
        remaining = np.setdiff1d(np.arange(len(labels)), np.asarray(idx), assume_unique=False)
        if len(remaining):
            extra = rng.choice(remaining, size=min(n - len(idx), len(remaining)), replace=False)
            idx.extend(extra)
    return np.asarray(idx, dtype=int)


def s_prediction_stratified(preds, labels, probs, n, rng):
    return s_class_stratified(preds, preds, probs, n, rng)


def s_uncertainty_weighted(preds, labels, probs, n, rng):
    if probs is None:
        return s_uniform(preds, labels, probs, n, rng)
    weights = 1.0 - probs.max(axis=1)
    weights = weights + 1e-8
    weights = weights / weights.sum()
    return rng.choice(len(labels), size=n, replace=False, p=weights)


def s_balanced(preds, labels, probs, n, rng):
    classes = np.unique(labels)
    per_class = max(1, n // len(classes))
    idx = []
    for cls in classes:
        pool = np.where(labels == cls)[0]
        idx.extend(rng.choice(pool, size=min(per_class, len(pool)), replace=False))

    if len(idx) > n:
        idx = list(rng.choice(np.asarray(idx), size=n, replace=False))
    elif len(idx) < n:
        remaining = np.setdiff1d(np.arange(len(labels)), np.asarray(idx), assume_unique=False)
        if len(remaining):
            extra = rng.choice(remaining, size=min(n - len(idx), len(remaining)), replace=False)
            idx.extend(extra)
    return np.asarray(idx, dtype=int)


SAMPLERS: Dict[str, SamplerFn] = {
    "uniform": s_uniform,
    "class_stratified": s_class_stratified,
    "pred_stratified": s_prediction_stratified,
    "uncertainty_weighted": s_uncertainty_weighted,
    "balanced": s_balanced,
}


@dataclass
class Cycle:
    cycle_id: int
    predictions: np.ndarray
    labels: np.ndarray
    probs: np.ndarray | None
    theta: float


def run_ablation(
    cycles: Sequence[Cycle],
    fractions: Sequence[float] = (0.05, 0.10, 0.30),
    n_seeds: int = 20,
    nested: bool = False,
) -> pd.DataFrame:
    """Run slice draws and record agreement with full-evaluation decisions."""
    rows: List[Dict[str, Any]] = []
    for cycle in cycles:
        n_total = len(cycle.labels)
        full_acc = float((cycle.predictions == cycle.labels).mean())
        full_decision = "promote" if full_acc >= cycle.theta else "hold"

        for seed in range(n_seeds):
            rng = np.random.default_rng(_seed(cycle.cycle_id, seed))
            if nested:
                perm = rng.permutation(n_total)
                sampler_items = [("uniform", None)]
            else:
                sampler_items = list(SAMPLERS.items())

            for fraction in sorted(fractions) if nested else fractions:
                n = max(1, int(round(fraction * n_total)))
                for name, fn in sampler_items:
                    if nested:
                        idx = perm[:n]
                    else:
                        idx = fn(cycle.predictions, cycle.labels, cycle.probs, n, rng)
                    slice_acc = float((cycle.predictions[idx] == cycle.labels[idx]).mean())
                    slice_decision = "promote" if slice_acc >= cycle.theta else "hold"
                    rows.append(
                        {
                            "cycle_id": cycle.cycle_id,
                            "seed": seed,
                            "fraction": fraction,
                            "sampler": name,
                            "nested": nested,
                            "full_acc": full_acc,
                            "slice_acc": slice_acc,
                            "full_decision": full_decision,
                            "slice_decision": slice_decision,
                            "agree": int(slice_decision == full_decision),
                            "silent_mp": int(
                                slice_decision == "promote" and full_decision == "hold"
                            ),
                        }
                    )

    return pd.DataFrame(rows)


def summarize_ablation(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize agreement, silent mis-promote, and seed-level variability."""
    rows = []
    for (sampler, fraction), group in df.groupby(["sampler", "fraction"]):
        n = len(group)
        agree_ci = wilson(int(group["agree"].sum()), n)
        silent_ci = wilson(int(group["silent_mp"].sum()), n)
        per_seed = group.groupby("seed")["agree"].mean()
        rows.append(
            {
                "sampler": sampler,
                "fraction": fraction,
                "n": n,
                "agree_pt": agree_ci.point,
                "agree_lo": agree_ci.lo,
                "agree_hi": agree_ci.hi,
                "silent_pt": silent_ci.point,
                "silent_lo": silent_ci.lo,
                "silent_hi": silent_ci.hi,
                "seed_std": float(per_seed.std(ddof=1)) if len(per_seed) > 1 else 0.0,
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values(["fraction", "agree_pt"], ascending=[True, False])
        .reset_index(drop=True)
    )


def _synth_cycles_with_probs(
    n: int = 40,
    n_val: int = 1000,
    n_classes: int = 4,
    seed: int = 0,
) -> List[Cycle]:
    rng = np.random.default_rng(seed)
    out = []
    for cycle_id in range(n):
        label_p = rng.dirichlet([1.0] * n_classes)
        labels = rng.choice(n_classes, size=n_val, p=label_p)
        rare_class = label_p.argmin()
        is_rare = labels == rare_class
        correct = rng.random(n_val) < np.where(is_rare, 0.70, 0.88)
        predictions = np.where(correct, labels, (labels + 1) % n_classes)

        probs = np.full((n_val, n_classes), 0.05)
        for j in range(n_val):
            probs[j, predictions[j]] = 0.85 if correct[j] else 0.5
        probs = probs / probs.sum(axis=1, keepdims=True)

        out.append(
            Cycle(
                cycle_id=cycle_id,
                predictions=predictions,
                labels=labels,
                probs=probs,
                theta=0.85,
            )
        )
    return out


if __name__ == "__main__":
    cycles = _synth_cycles_with_probs(n=20, n_val=500, n_classes=4)
    df = run_ablation(cycles, fractions=(0.05, 0.10, 0.30), n_seeds=5, nested=False)
    summary = summarize_ablation(df)
    print("=== Slice sampling ablation (imbalanced 4-class synthetic) ===")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
