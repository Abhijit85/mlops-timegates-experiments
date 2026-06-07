#!/usr/bin/env python3
"""Benchmark runner for AG News and TweetEval Hate-Speech cycles.

Adds two reviewer-requested benchmarks:

* AG News, a non-saturated 4-way NLP classification task;
* TweetEval Hate-Speech, including a 90/10-skewed training variant.

This file does not re-implement QLoRA training. It provides dataset loading,
controlled train-pool subsampling, class-imbalance construction, and JSONL log
emission in the format consumed by `scripts/baseline_comparison.py`.

Expected user-supplied hook:
    train_and_predict(train_ds, val_ds, cycle_cfg) -> (val_preds, val_probs)
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Callable, Iterable, List, Optional, Sequence, Tuple

import numpy as np


def _load_agnews():
    from datasets import load_dataset

    dataset = load_dataset("ag_news")
    return dataset["train"], dataset["test"]


def _load_tweeteval_hate():
    from datasets import load_dataset

    dataset = load_dataset("tweet_eval", "hate")
    return dataset["train"], dataset["test"], dataset["validation"]


def _seed(*parts: int) -> int:
    return int(np.random.SeedSequence([int(part) for part in parts]).generate_state(1)[0])


def imbalance_subset(
    dataset,
    label_col: str = "label",
    target_ratio: float = 0.10,
    minority_class: int = 1,
    seed: int = 0,
):
    """Downsample minority_class so it makes up target_ratio of the dataset."""
    if not 0 < target_ratio < 1:
        raise ValueError("target_ratio must be in (0, 1)")

    rng = np.random.default_rng(seed)
    labels = np.asarray(dataset[label_col])
    minority_idx = np.where(labels == minority_class)[0]
    majority_idx = np.where(labels != minority_class)[0]
    n_majority = len(majority_idx)
    n_minority_target = int(round(target_ratio * n_majority / (1 - target_ratio)))
    n_minority_target = min(n_minority_target, len(minority_idx))
    chosen_minority = rng.choice(minority_idx, size=n_minority_target, replace=False)
    keep = np.sort(np.concatenate([majority_idx, chosen_minority]))
    return dataset.select(keep.tolist())


@dataclass(frozen=True)
class CycleConfig:
    cycle_id: int
    tau_label: float
    tau_train: float
    theta: float
    seed: int
    benchmark: str


@dataclass(frozen=True)
class CycleResult:
    cycle_id: int
    benchmark: str
    tau_label: float
    tau_train: float
    theta: float
    val_preds: np.ndarray
    val_labels: np.ndarray
    val_probs: Optional[np.ndarray]
    full_acc: float
    full_decision: str


def _train_and_predict_stub(
    train_ds,
    val_ds,
    cfg: CycleConfig,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    raise NotImplementedError(
        "Replace _train_and_predict_stub with your QLoRA fine-tune. "
        "Expected return: (val_preds, val_probs)."
    )


def run_cycles(
    cycle_configs: Sequence[CycleConfig],
    output_jsonl: str,
    train_and_predict: Callable[
        [Any, Any, CycleConfig],
        Tuple[np.ndarray, Optional[np.ndarray]],
    ] = _train_and_predict_stub,
) -> None:
    """Run configured cycles and emit JSONL records for baseline comparison."""
    os.makedirs(os.path.dirname(output_jsonl) or ".", exist_ok=True)
    with open(output_jsonl, "w") as fh:
        for cfg in cycle_configs:
            train_ds, val_ds = _load_for_benchmark(cfg.benchmark)
            train_ds = _subsample_for_cycle(train_ds, cfg)

            val_preds, val_probs = train_and_predict(train_ds, val_ds, cfg)
            val_preds = np.asarray(val_preds, dtype=int)
            if val_probs is not None:
                val_probs = np.asarray(val_probs, dtype=float)
            val_labels = np.asarray(val_ds["label"], dtype=int)
            full_acc = float((val_preds == val_labels).mean())
            full_decision = "promote" if full_acc >= cfg.theta else "hold"

            record = {
                "cycle_id": cfg.cycle_id,
                "benchmark": cfg.benchmark,
                "tau_label": cfg.tau_label,
                "tau_train": cfg.tau_train,
                "theta": cfg.theta,
                "cycle_seed": cfg.seed,
                "predictions": val_preds.tolist(),
                "labels": val_labels.tolist(),
                "probs": val_probs.tolist() if val_probs is not None else None,
                "full_acc": full_acc,
                "full_decision": full_decision,
            }
            fh.write(json.dumps(record) + "\n")
            fh.flush()


def _load_for_benchmark(name: str):
    if name == "agnews":
        return _load_agnews()
    if name == "tweeteval_hate":
        train, _test, validation = _load_tweeteval_hate()
        return train, validation
    if name == "tweeteval_hate_skewed":
        train, _test, validation = _load_tweeteval_hate()
        train = imbalance_subset(train, target_ratio=0.10, minority_class=1, seed=0)
        return train, validation
    raise ValueError(f"Unknown benchmark: {name}")


def _subsample_for_cycle(train_ds, cfg: CycleConfig):
    """Apply tau_label and tau_train fractions to the training pool."""
    if not 0 < cfg.tau_label <= 1:
        raise ValueError("tau_label must be in (0, 1]")
    if not 0 < cfg.tau_train <= 1:
        raise ValueError("tau_train must be in (0, 1]")

    rng = np.random.default_rng(_seed(cfg.cycle_id, cfg.seed))
    n_total = len(train_ds)
    n_labeled = max(1, int(round(cfg.tau_label * n_total)))
    n_train = max(1, int(round(cfg.tau_train * n_labeled)))
    perm = rng.permutation(n_total)
    return train_ds.select(perm[:n_train].tolist())


def default_grid(benchmark: str, theta: float, n_seeds: int = 4) -> List[CycleConfig]:
    """Return the 3 x 3 x n_seeds grid used by the SST-2 experiments."""
    return custom_grid(
        benchmark=benchmark,
        theta=theta,
        tau_labels=(0.25, 0.50, 1.00),
        tau_trains=(0.25, 0.50, 1.00),
        n_seeds=n_seeds,
    )


def custom_grid(
    benchmark: str,
    theta: float,
    tau_labels: Iterable[float],
    tau_trains: Iterable[float],
    n_seeds: int = 4,
) -> List[CycleConfig]:
    """Return an arbitrary tau_label x tau_train x seed grid."""
    out = []
    cycle_id = 0
    for tau_label in tau_labels:
        for tau_train in tau_trains:
            for seed in range(n_seeds):
                out.append(
                    CycleConfig(
                        cycle_id=cycle_id,
                        tau_label=tau_label,
                        tau_train=tau_train,
                        theta=theta,
                        seed=seed,
                        benchmark=benchmark,
                    )
                )
                cycle_id += 1
    return out


def shard_configs(
    cycle_configs: Sequence[CycleConfig],
    shard_index: int,
    num_shards: int,
) -> List[CycleConfig]:
    """Round-robin shard configs for parallel execution."""
    if num_shards <= 0:
        raise ValueError("num_shards must be positive")
    if not 0 <= shard_index < num_shards:
        raise ValueError("shard_index must be in [0, num_shards)")
    return [cfg for i, cfg in enumerate(cycle_configs) if (i % num_shards) == shard_index]


if __name__ == "__main__":
    agnews_grid = default_grid("agnews", theta=0.90, n_seeds=4)
    print(f"AG News grid: {len(agnews_grid)} cycles")
    hate_grid = default_grid("tweeteval_hate_skewed", theta=0.62, n_seeds=4)
    print(f"TweetEval-hate (skewed) grid: {len(hate_grid)} cycles")
