#!/usr/bin/env python3
"""Per-dataset confidence-proxy diagnostic -- explains where PPI helps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd


def load_scores_correct(path: str) -> Tuple[np.ndarray, np.ndarray]:
    scores, correct = [], []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        preds = np.asarray(obj["predictions"], dtype=int)
        labels = np.asarray(obj["labels"], dtype=int)
        c = (preds == labels).astype(int)
        if obj.get("scores") is not None:
            s = np.asarray(obj["scores"], dtype=float)
        elif obj.get("probs") is not None:
            p = np.asarray(obj["probs"], dtype=float)
            s = p.max(axis=1) if p.ndim == 2 else np.clip(p, 0.0, 1.0)
        else:
            raise ValueError("cycle needs probs or scores")
        scores.append(s)
        correct.append(c)
    return np.concatenate(scores), np.concatenate(correct)


def ece(scores: np.ndarray, correct: np.ndarray, bins: int) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(scores, edges) - 1, 0, bins - 1)
    n = len(scores)
    total = 0.0
    for b in range(bins):
        mask = idx == b
        if not mask.any():
            continue
        conf = scores[mask].mean()
        acc = correct[mask].mean()
        total += (mask.sum() / n) * abs(conf - acc)
    return float(total)


def auroc(scores: np.ndarray, correct: np.ndarray) -> float:
    pos = scores[correct == 1]
    neg = scores[correct == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    _, inv, counts = np.unique(scores, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts))
    np.add.at(sums, inv, ranks)
    ranks = (sums / counts)[inv]
    r_pos = ranks[correct == 1].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def diagnose(name: str, path: str, bins: int) -> dict:
    scores, correct = load_scores_correct(path)
    corr = float(np.corrcoef(scores, correct)[0, 1]) if correct.std() != 0 else float("nan")
    return {
        "dataset": name,
        "n_examples": int(len(scores)),
        "mean_acc": round(float(correct.mean()), 4),
        "mean_conf": round(float(scores.mean()), 4),
        "ECE": round(ece(scores, correct, bins), 4),
        "corr_score_correct": round(corr, 4) if corr == corr else float("nan"),
        "AUROC": round(auroc(scores, correct), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pool", action="append", required=True, help="NAME:POOL_PATH (repeatable)")
    ap.add_argument("--bins", type=int, default=15)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rows = []
    for spec in args.pool:
        name, path = spec.split(":", 1)
        rows.append(diagnose(name, path, args.bins))
    out = pd.DataFrame(rows).sort_values("corr_score_correct", ascending=False)

    print("Proxy quality per dataset (higher corr / AUROC and lower ECE => PPI helps more)\n")
    print(out.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(
        "\nReading guide: PPI's rectifier exploits corr_score_correct; near 0 (or AUROC near 0.5) it cannot help and, if miscalibrated (high ECE), can hurt. Rank the datasets here against where PPI won/lost the theta sweep -- they should track."
    )
    if args.out:
        out.to_csv(args.out, index=False)
        print(f"\nsaved -> {args.out}")


if __name__ == "__main__":
    main()
