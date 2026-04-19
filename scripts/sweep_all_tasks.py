#!/usr/bin/env python3
"""
sweep_all_tasks.py — Master sweep runner for all TIMEGATE EMNLP experiments.

Runs the full budget grid across:
  - nlp_ner:  CoNLL-2003 NER  (BERT-base, entity F1, 120 items/hr)
  - nlp_cls:  SST-2 CLS       (BERT-base, accuracy,   1200 items/hr)
  - nlp_nli:  GLUE RTE NLI    (BERT-base, accuracy,   300 items/hr)
  - tabular:  Adult + XGBoost (F1 macro, simulated)

Usage (from the repo root OR from anywhere):

  # Full run
  python scripts/sweep_all_tasks.py --tasks ner cls nli tabular --seeds 3

  # Quick validation run (1 seed, smallest Δτ only)
  python scripts/sweep_all_tasks.py --tasks ner cls --seeds 1 --delta_tau 0.5

  # Resume after interruption
  python scripts/sweep_all_tasks.py --tasks ner cls nli --seeds 3 --resume

  # Dry-run: print what would execute without running anything
  python scripts/sweep_all_tasks.py --tasks ner --seeds 1 --delta_tau 0.5 --dry_run

Estimated wall-clock time (single A100 GPU):
  NER  full sweep (3 Δτ × 41 splits × 3 seeds = 369 runs): ~4-6 hours
  CLS  full sweep (3 Δτ × 41 splits × 3 seeds = 369 runs): ~2-3 hours
  NLI  full sweep (3 Δτ × 41 splits × 3 seeds = 369 runs): ~1-2 hours
  Tabular full sweep: ~15-30 minutes (CPU)
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path

import yaml

# Resolve repo root from this file's location so the script is CWD-independent.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_ROOT = _REPO_ROOT / "src"

for _path in (str(_REPO_ROOT), str(_SRC_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)


CONFIGS = {
    "ner": "configs/nlp_ner_sweep.yaml",
    "cls": "configs/nlp_cls_sweep.yaml",
    "nli": "configs/nlp_nli_sweep.yaml",
    "tabular": "configs/tabular_sweep.yaml",
}

TASK_KEY = {
    "ner": "nlp_ner",
    "cls": "nlp_cls",
    "nli": "nlp_nli",
    "tabular": "tabular",
}


def combos(grid: dict) -> list[dict]:
    """Enumerate all (tau_label, tau_train, tau_eval) combinations."""
    keys = ["tau_label_hours", "tau_train_hours", "tau_eval_hours"]
    return [
        dict(zip(keys, values))
        for values in itertools.product(*[grid[k] for k in keys])
    ]


def is_feasible(combo: dict, delta_tau: float) -> bool:
    return sum(combo.values()) <= delta_tau + 1e-9


def already_ran(
    runs_dir: str,
    task_key: str,
    delta_tau: float,
    label: float,
    train: float,
    evalt: float,
    seed: int,
) -> bool:
    """Return True if this exact configuration already produced a metrics.json."""
    import glob

    pattern = os.path.join(runs_dir, f"*{task_key}*", "metrics.json")
    for jpath in glob.glob(pattern):
        try:
            with open(jpath, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
            budgets = payload.get("budgets", {})
            if (
                payload.get("seed") == seed
                and abs(budgets.get("tau_label_h", -1) - label) < 1e-6
                and abs(budgets.get("tau_train_h", -1) - train) < 1e-6
                and abs(budgets.get("tau_eval_h", -1) - evalt) < 1e-6
                and abs(budgets.get("delta_tau_h", -1) - delta_tau) < 1e-6
            ):
                return True
        except Exception:
            continue
    return False


def _import_runners() -> dict:
    """Import task runners once so path issues surface immediately."""
    runners: dict = {}

    try:
        from experiments.run_nlp import run as _nlp_run

        runners["nlp"] = _nlp_run
    except ImportError as exc:
        print(f"[WARN] Could not import experiments.run_nlp: {exc}")
        print(f"       Repo root resolved to: {_REPO_ROOT}")
        print(f"       sys.path: {sys.path}")
        runners["nlp"] = None

    try:
        from experiments.run_nli import run_nli as _nli_run

        runners["nli"] = _nli_run
    except ImportError as exc:
        print(f"[WARN] Could not import experiments.run_nli: {exc}")
        runners["nli"] = None

    try:
        from experiments.run_experiment import run as _tabular_run

        runners["tabular"] = _tabular_run
    except ImportError as exc:
        print(f"[WARN] Could not import experiments.run_experiment: {exc}")
        runners["tabular"] = None

    return runners


_RUNNERS = _import_runners()


def _get_runner(task_name: str):
    key = "nlp" if task_name in ("ner", "cls") else task_name
    runner = _RUNNERS.get(key)
    if runner is None:
        raise RuntimeError(
            f"Runner for '{task_name}' failed to import. "
            f"Check the [WARN] messages above.\n"
            f"Repo root: {_REPO_ROOT}\n"
            f"sys.path:  {sys.path}"
        )
    return runner


def run_task_sweep(
    task_name: str,
    cfg_path: str,
    seeds: int,
    delta_tau_override: float | None,
    runs_dir: str,
    resume: bool,
    dry_run: bool,
) -> None:
    print(f"\n{'=' * 70}")
    print(f"  Task  : {task_name.upper()}")
    print(f"  Config: {cfg_path}")
    print(f"{'=' * 70}")

    cfg_full = _REPO_ROOT / cfg_path
    if not cfg_full.exists():
        print(f"[ERROR] Config not found: {cfg_full}")
        return

    with open(cfg_full, "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)

    sweep = cfg["sweep"]
    grid = {
        key: sweep[key]
        for key in ("tau_label_hours", "tau_train_hours", "tau_eval_hours")
    }
    task_key = TASK_KEY[task_name]
    run_fn = _get_runner(task_name)

    dt_list = sweep.get("delta_tau_hours", [0.5])
    if not isinstance(dt_list, list):
        dt_list = [float(dt_list)]
    else:
        dt_list = [float(value) for value in dt_list]
    if delta_tau_override is not None:
        dt_list = [float(delta_tau_override)]

    total_runs = 0
    total_skipped = 0
    total_resumed = 0
    start_time = time.time()

    all_combos = combos(grid)

    for delta_tau in dt_list:
        feasible = [combo for combo in all_combos if is_feasible(combo, delta_tau)]
        infeasible_count = len(all_combos) - len(feasible)

        print(
            f"\n  Δτ = {delta_tau}h  →  {len(feasible)} feasible "
            f"({infeasible_count} infeasible, {len(all_combos)} total)"
        )

        if not feasible:
            min_sum = min(sum(combo.values()) for combo in all_combos)
            print(
                f"  [WARN] No feasible configs at Δτ={delta_tau}h. "
                f"Smallest budget sum in grid: {min_sum:.4f}h. "
                "Increase Δτ or expand the grid."
            )
            total_skipped += infeasible_count
            continue

        for combo in feasible:
            total_cost = sum(combo.values())

            if dry_run:
                print(
                    f"  [DRY]  τ_l={combo['tau_label_hours']:.2f}  "
                    f"τ_t={combo['tau_train_hours']:.2f}  "
                    f"τ_e={combo['tau_eval_hours']:.2f}  "
                    f"sum={total_cost:.2f}  seeds={list(range(7, 7 + seeds))}"
                )
                total_runs += seeds
                continue

            cfg_run = dict(cfg)
            cfg_run.pop("sweep", None)
            cfg_run["budgets"] = {"delta_tau_hours": delta_tau, **combo}
            cfg_run["task"] = task_key

            for seed_index in range(seeds):
                seed = 7 + seed_index

                if resume and already_ran(
                    runs_dir,
                    task_key,
                    delta_tau,
                    combo["tau_label_hours"],
                    combo["tau_train_hours"],
                    combo["tau_eval_hours"],
                    seed,
                ):
                    total_resumed += 1
                    continue

                print(
                    f"  [RUN] Δτ={delta_tau}h  "
                    f"τ_l={combo['tau_label_hours']:.2f}  "
                    f"τ_t={combo['tau_train_hours']:.2f}  "
                    f"τ_e={combo['tau_eval_hours']:.2f}  "
                    f"seed={seed}"
                )
                try:
                    run_fn(cfg_run, seed)
                    total_runs += 1
                except KeyboardInterrupt:
                    print("\n[!] Interrupted by user.")
                    sys.exit(0)
                except Exception as exc:
                    print(f"  [ERROR] seed={seed}: {exc}")

        total_skipped += infeasible_count

    elapsed = time.time() - start_time
    tag = "[DRY RUN]" if dry_run else ""
    print(f"\n  {'─' * 40}")
    print(f"  {task_name.upper()} sweep complete {tag}")
    print(f"  Completed : {total_runs}")
    print(f"  Skipped   : {total_skipped} (infeasible grid points)")
    print(f"  Resumed   : {total_resumed} (already done)")
    print(f"  Elapsed   : {elapsed / 60:.1f} min")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="TIMEGATE master sweep runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--tasks",
        nargs="+",
        default=["ner", "cls"],
        choices=list(CONFIGS.keys()),
        help="Tasks to run (default: ner cls)",
    )
    ap.add_argument(
        "--seeds",
        type=int,
        default=3,
        help="Seeds per configuration — seeds are 7, 8, … 6+N (default: 3)",
    )
    ap.add_argument(
        "--delta_tau",
        type=float,
        default=None,
        help="Override Δτ for all tasks (e.g. 0.5 for smoke test)",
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
    ap.add_argument(
        "--dry_run",
        action="store_true",
        help="Print what would run without executing anything",
    )
    args = ap.parse_args()

    runs_dir = str((_REPO_ROOT / args.runs_dir).resolve())
    os.makedirs(runs_dir, exist_ok=True)

    print(f"\n{'=' * 70}")
    print(f"  TIMEGATE EMNLP Sweep{'  [DRY RUN]' if args.dry_run else ''}")
    print(f"  Repo root : {_REPO_ROOT}")
    print(f"  Tasks     : {args.tasks}")
    print(f"  Seeds     : {args.seeds}  (seeds {7}–{6 + args.seeds})")
    print(f"  Δτ        : {args.delta_tau if args.delta_tau is not None else 'from config'}")
    print(f"  Runs dir  : {runs_dir}")
    print(f"  Resume    : {args.resume}")
    print(f"{'=' * 70}")

    for task in args.tasks:
        run_task_sweep(
            task_name=task,
            cfg_path=CONFIGS[task],
            seeds=args.seeds,
            delta_tau_override=args.delta_tau,
            runs_dir=runs_dir,
            resume=args.resume,
            dry_run=args.dry_run,
        )

    print(f"\n{'=' * 70}")
    print("  All sweeps complete.")
    if not args.dry_run:
        print("  Generate figures:")
        print("    python scripts/analyze_results.py \\")
        print(f"        --runs_dir {runs_dir} --out_dir figures --format pdf")
    print(f"{'=' * 70}\n")


if __name__ == "__main__":
    main()
