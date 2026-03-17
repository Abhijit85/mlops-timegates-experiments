"""
Budget sweep for NLP experiments.

Usage:
  python -m experiments.sweep_nlp --config configs/nlp_ner_sweep.yaml --seeds 3
  python -m experiments.sweep_nlp --config configs/nlp_cls_sweep.yaml --seeds 3
"""

import argparse
import os
import itertools
import time
import yaml

from experiments.run_nlp import run


def combos(vals):
    keys = ["tau_label_hours", "tau_train_hours", "tau_eval_hours"]
    for v in itertools.product(*[vals[k] for k in keys]):
        yield dict(zip(keys, v))


def main():
    ap = argparse.ArgumentParser(description="TIMEGATE-NLP budget sweep")
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--delta_tau", type=float, default=None,
                    help="Override sweep delta_tau_hours (for multi-window runs)")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    sweep = cfg["sweep"]
    grid = {
        "tau_label_hours": sweep["tau_label_hours"],
        "tau_train_hours": sweep["tau_train_hours"],
        "tau_eval_hours": sweep["tau_eval_hours"],
    }

    delta_taus = sweep.get("delta_tau_hours", [0.5])
    if not isinstance(delta_taus, list):
        delta_taus = [delta_taus]
    if args.delta_tau is not None:
        delta_taus = [args.delta_tau]

    total_runs = 0
    total_skipped = 0
    labels_per_hour = float(cfg.get("scope", {}).get("labels_per_hour", 0.0))
    min_tau_label = (1.0 / labels_per_hour) if labels_per_hour > 0 else 0.0

    for delta_tau in delta_taus:
        print(f"\n{'='*60}")
        print(f"  Δτ = {delta_tau}h")
        print(f"{'='*60}")

        for c in combos(grid):
            if c["tau_label_hours"] + 1e-12 < min_tau_label:
                total_skipped += 1
                print(
                    f"[Skip] τ_l={c['tau_label_hours']}h is below minimum "
                    f"{min_tau_label:.6f}h (=1/labels_per_hour)"
                )
                continue

            total_cost = c["tau_label_hours"] + c["tau_train_hours"] + c["tau_eval_hours"]
            if sweep.get("constraint", "sum_leq_delta_tau") == "sum_leq_delta_tau":
                if total_cost > delta_tau + 1e-9:
                    total_skipped += 1
                    continue

            # Build config for this grid point
            cfg_run = dict(cfg)
            cfg_run.pop("sweep", None)  # Remove sweep section
            cfg_run["budgets"] = {
                "delta_tau_hours": delta_tau,
                **c,
            }

            for s in range(args.seeds):
                seed = 7 + s
                print(f"\n[Sweep] Δτ={delta_tau}h  τ_l={c['tau_label_hours']}  "
                      f"τ_t={c['tau_train_hours']}  τ_e={c['tau_eval_hours']}  seed={seed}")
                try:
                    run(cfg_run, seed=seed)
                    total_runs += 1
                except Exception as e:
                    print(f"[ERROR] {e}")

    print(f"\n{'='*60}")
    print(f"Completed {total_runs} runs ({total_skipped} grid points skipped as infeasible)")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
