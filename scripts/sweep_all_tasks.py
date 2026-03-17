#!/usr/bin/env python3
"""
sweep_all_tasks.py — Master sweep runner for all TIMEGATE EMNLP experiments.

Runs the full budget grid across:
  - nlp_ner:  CoNLL-2003 NER  (BERT-base, entity F1, 120 items/hr)
  - nlp_cls:  SST-2 CLS       (BERT-base, accuracy,   1200 items/hr)
  - nlp_nli:  GLUE RTE NLI    (BERT-base, accuracy,   300 items/hr)
  - tabular:  Adult + XGBoost (F1 macro, simulated)

Usage (from the repo root):
  # Full run — all tasks, all Δτ values, 3 seeds each
  python scripts/sweep_all_tasks.py --tasks ner cls nli tabular --seeds 3

  # Quick validation run (1 seed, smallest Δτ only)
  python scripts/sweep_all_tasks.py --tasks ner cls --seeds 1 --delta_tau 0.5

  # Resume after interruption (skips existing run dirs)
  python scripts/sweep_all_tasks.py \
      --tasks ner cls nli tabular --seeds 3 --resume

Estimated wall-clock time (single A100 GPU):
  NER  full sweep: ~2-4 hours
  CLS  full sweep: ~1-2 hours
  NLI  full sweep (3x3x41 = 369 runs): ~1-2 hours
  Tabular full sweep: ~15-30 minutes (CPU)
  Total: ~4-9 hours. Use --delta_tau 0.5 for a smoke test.
"""

from __future__ import annotations

import argparse
import itertools
import os
import sys
import time

import yaml

# ── Config paths ──────────────────────────────────────────────────────────────
CONFIGS = {
    "ner":     "configs/nlp_ner_sweep.yaml",
    "cls":     "configs/nlp_cls_sweep.yaml",
    "nli":     "configs/nlp_nli_sweep.yaml",
    "tabular": "configs/tabular_sweep.yaml",
}

TASK_RUNNERS = {
    "ner":     ("experiments.run_ner",        "nlp_ner"),
    "cls":     ("experiments.run_cls",        "nlp_cls"),
    "nli":     ("experiments.run_nli",        "nlp_nli"),
    "tabular": ("experiments.run_experiment", "tabular"),
}


def combos(grid: dict) -> list:
    keys = ["tau_label_hours", "tau_train_hours", "tau_eval_hours"]
    return [
        dict(zip(keys, v))
        for v in itertools.product(*[grid[k] for k in keys])
    ]


def already_ran(
    runs_dir: str,
    task_key: str,
    dt: float,
    label: float,
    train: float,
    evalt: float,
    seed: int,
) -> bool:
    """Check if this exact configuration was already run (for --resume)."""
    import glob
    import json

    pattern = os.path.join(runs_dir, f"*{task_key}*", "metrics.json")
    for jpath in glob.glob(pattern):
        try:
            d = json.load(open(jpath))
            b = d.get("budgets", {})
            if (
                d.get("seed") == seed
                and abs(b.get("tau_label_h", -1) - label) < 1e-6
                and abs(b.get("tau_train_h", -1) - train) < 1e-6
                and abs(b.get("tau_eval_h", -1) - evalt) < 1e-6
                and abs(b.get("delta_tau_h", -1) - dt) < 1e-6
            ):
                return True
        except Exception:
            continue
    return False


def _load_runner(task_name: str):
    """Import and return the run function for the given task."""
    sys.path.insert(0, "src")
    if task_name == "tabular":
        from experiments.run_experiment import run as run_fn
    elif task_name == "nli":
        from experiments.run_nli import run_nli as _fn

        def run_fn(cfg, seed):  # noqa: E306
            return _fn(cfg, seed)
    elif task_name == "cls":
        from experiments.run_cls import run_cls as _fn

        def run_fn(cfg, seed):  # noqa: E306
            return _fn(cfg, seed)
    elif task_name == "ner":
        from experiments.run_ner import run_ner as _fn

        def run_fn(cfg, seed):  # noqa: E306
            return _fn(cfg, seed)
    else:
        raise ValueError(f"Unsupported task: {task_name}")
    return run_fn


def run_task_sweep(
    task_name: str,
    cfg_path: str,
    seeds: int,
    delta_tau_override: float | None,
    runs_dir: str,
    resume: bool,
):
    """Execute the full budget sweep for one task."""
    print(f"\n{'=' * 70}")
    print(f"  Task: {task_name.upper()}   Config: {cfg_path}")
    print(f"{'=' * 70}")

    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    sweep = cfg["sweep"]
    grid = {
        k: sweep[k]
        for k in ("tau_label_hours", "tau_train_hours", "tau_eval_hours")
    }
    dt_list = sweep.get("delta_tau_hours", [0.5])
    if not isinstance(dt_list, list):
        dt_list = [dt_list]
    if delta_tau_override is not None:
        dt_list = [delta_tau_override]

    _, task_key = TASK_RUNNERS[task_name]
    run_fn = _load_runner(task_name)

    total_runs = 0
    total_skipped = 0
    total_resumed = 0
    start_time = time.time()

    for dt in dt_list:
        print(f"\n  Δτ = {dt}h")
        for c in combos(grid):
            total_cost = sum(c.values())
            if total_cost > dt + 1e-9:
                total_skipped += 1
                continue

            cfg_run = dict(cfg)
            cfg_run.pop("sweep", None)
            cfg_run["budgets"] = {"delta_tau_hours": dt, **c}
            cfg_run["task"] = task_key

            for si in range(seeds):
                seed = 7 + si
                if resume and already_ran(
                    runs_dir,
                    task_key,
                    dt,
                    c["tau_label_hours"],
                    c["tau_train_hours"],
                    c["tau_eval_hours"],
                    seed,
                ):
                    total_resumed += 1
                    continue

                tl = c["tau_label_hours"]
                tt = c["tau_train_hours"]
                te = c["tau_eval_hours"]
                print(
                    f"  [RUN] Δτ={dt}h  τ_l={tl:.2f}"
                    f"  τ_t={tt:.2f}  τ_e={te:.2f}  seed={seed}"
                )
                try:
                    run_fn(cfg_run, seed)
                    total_runs += 1
                except KeyboardInterrupt:
                    print("\n[!] Interrupted by user.")
                    sys.exit(0)
                except Exception as e:
                    print(f"  [ERROR] {e}")

    elapsed = time.time() - start_time
    print(f"\n  ─── {task_name.upper()} sweep complete ───")
    print(f"  Completed: {total_runs} runs")
    print(f"  Skipped (infeasible): {total_skipped}")
    print(f"  Resumed (already done): {total_resumed}")
    print(f"  Elapsed: {elapsed / 60:.1f} min")


def main():
    ap = argparse.ArgumentParser(description="TIMEGATE master sweep runner")
    ap.add_argument(
        "--tasks",
        nargs="+",
        default=["ner", "cls", "nli", "tabular"],
        choices=list(CONFIGS.keys()),
        help="Tasks to run (default: all)",
    )
    ap.add_argument(
        "--seeds",
        type=int,
        default=3,
        help="Number of seeds per configuration (default: 3)",
    )
    ap.add_argument(
        "--delta_tau",
        type=float,
        default=None,
        help="Override Δτ — e.g. 0.5 for a quick smoke test",
    )
    ap.add_argument(
        "--runs_dir",
        default="artifacts/runs",
        help="Output directory for run artifacts",
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        help="Skip already-completed configurations",
    )
    args = ap.parse_args()

    os.makedirs(args.runs_dir, exist_ok=True)

    print(f"\n{'=' * 70}")
    print("  TIMEGATE EMNLP Master Sweep")
    print(f"  Tasks: {args.tasks}")
    print(f"  Seeds: {args.seeds}")
    print(f"  Δτ override: {args.delta_tau}")
    print(f"  Resume: {args.resume}")
    print(f"{'=' * 70}")

    for task in args.tasks:
        cfg_path = CONFIGS[task]
        if not os.path.isfile(cfg_path):
            print(f"[WARN] Config not found for {task}: {cfg_path} — skipping.")
            continue
        run_task_sweep(
            task_name=task,
            cfg_path=cfg_path,
            seeds=args.seeds,
            delta_tau_override=args.delta_tau,
            runs_dir=args.runs_dir,
            resume=args.resume,
        )

    print(f"\n{'=' * 70}")
    print("  All sweeps complete.")
    print(
        "  Generate figures: python scripts/analyze_results.py"
        f" --runs_dir {args.runs_dir}"
    )
    print(f"{'=' * 70}\n")


if __name__ == "__main__":
    main()
