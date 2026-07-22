#!/usr/bin/env python3
"""Generate synthetic cycle pools for post-hoc gate comparisons."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def beta_from_mode(mode: float, concentration: float) -> tuple[float, float]:
    concentration = max(concentration, 2.01)
    alpha = 1.0 + mode * (concentration - 2.0)
    beta = concentration - alpha
    return alpha, beta


def make_cycles(
    n_cycles: int,
    n_val: int,
    theta: float,
    mode: float,
    calibration: float,
    concentration: float,
    seed: int,
) -> list[dict[str, object]]:
    rng = np.random.default_rng(seed)
    alpha, beta = beta_from_mode(mode, concentration)
    cycles = []
    for cycle_id in range(n_cycles):
        cycle_acc = float(rng.beta(alpha, beta))
        latent = np.clip(
            rng.beta(cycle_acc * 40 + 1, (1 - cycle_acc) * 40 + 1, size=n_val),
            1e-4,
            1 - 1e-4,
        )
        correct = rng.binomial(1, latent, size=n_val).astype(int)
        noise = rng.random(n_val)
        scores = np.clip(calibration * latent + (1.0 - calibration) * noise, 1e-4, 1 - 1e-4)
        cycles.append(
            {
                "cycle_id": cycle_id,
                "predictions": correct.tolist(),
                "labels": np.ones(n_val, dtype=int).tolist(),
                "scores": scores.tolist(),
                "theta": theta,
                "cycle_seed": cycle_id,
            }
        )
    return cycles


def generate_pools(
    n_cycles: int,
    n_val: int,
    theta: float,
    mode: float,
    cycle_kappa: float = 30.0,
    example_kappa: float = 40.0,
    calibration: float = 0.9,
    seed: int = 0,
) -> list[dict[str, object]]:
    """Compatibility wrapper for synthetic calibration sweeps.

    `cycle_kappa` controls how concentrated the cycle-level accuracy
    distribution is around `mode`. `example_kappa` controls how tightly the
    per-example latent correctness tracks the cycle-level accuracy.
    """
    rng = np.random.default_rng(seed)
    alpha, beta = beta_from_mode(mode, cycle_kappa)
    cycles = []
    for cycle_id in range(n_cycles):
        cycle_acc = float(rng.beta(alpha, beta))
        latent = np.clip(
            rng.beta(
                cycle_acc * example_kappa + 1,
                (1 - cycle_acc) * example_kappa + 1,
                size=n_val,
            ),
            1e-4,
            1 - 1e-4,
        )
        correct = rng.binomial(1, latent, size=n_val).astype(int)
        noise = rng.random(n_val)
        scores = np.clip(
            calibration * latent + (1.0 - calibration) * noise,
            1e-4,
            1 - 1e-4,
        )
        cycles.append(
            {
                "cycle_id": cycle_id,
                "predictions": correct.tolist(),
                "labels": np.ones(n_val, dtype=int).tolist(),
                "scores": scores.tolist(),
                "theta": theta,
                "cycle_seed": cycle_id,
            }
        )
    return cycles


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--n-cycles", type=int, default=100)
    parser.add_argument("--n-val", type=int, default=1000)
    parser.add_argument("--theta", type=float, default=0.85)
    parser.add_argument("--mode", type=float, default=0.88)
    parser.add_argument("--calibration", type=float, default=0.9)
    parser.add_argument("--concentration", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cycles = make_cycles(
        n_cycles=args.n_cycles,
        n_val=args.n_val,
        theta=args.theta,
        mode=args.mode,
        calibration=args.calibration,
        concentration=args.concentration,
        seed=args.seed,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for cycle in cycles:
            fh.write(json.dumps(cycle) + "\n")


if __name__ == "__main__":
    main()
