"""
TIMEGATE-NLP experiment runner.

Supports tasks:
  - nlp_ner:  CoNLL-2003 NER with BERT-base (entity-level F1)
  - nlp_cls:  SST-2 text classification with BERT-base (accuracy)

Usage:
  python -m experiments.run_nlp --config configs/nlp_ner_baseline.yaml --seed 7
  python -m experiments.run_nlp --config configs/nlp_cls_baseline.yaml --seed 7
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import yaml
import numpy as np

# Make module execution work without requiring PYTHONPATH=src.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from core.utils import set_all_seeds, ensure_dir, save_json, now_ts, snapshot_run_info
from core.gates import (
    absolute_gate, metric_availability,
    gate_abs_timebounded, gate_rel_timebounded,
)
from core.scope import ScopeCalib, label_capacity, train_iterations
from core.time_budget import plan_time_budget
from core.build_state import BuildRegistry, BuildState
from core.datasets_nlp import load_conll2003, load_sst2, inject_label_noise
from core.models_nlp import (
    build_ner_model, build_cls_model,
    train_nlp_with_time_budget,
    predict_ner, predict_cls,
)
from core.metrics_nlp import compute_ner_metrics, compute_cls_metrics


SHARED_HF_HOME = "/mnt/shared/shared_hf_home"
SHARED_HF_HUB_CACHE = f"{SHARED_HF_HOME}/hub"


def resolve_thresholds(cfg):
    abs_thr, delta_thr, metric_names = {}, {}, []
    for m in cfg["gates"]["metrics"]:
        name = m["name"]
        metric_names.append(name)
        if "absolute_threshold" in m:
            abs_thr[name] = float(m["absolute_threshold"])
        if "delta_threshold" in m:
            delta_thr[name] = float(m["delta_threshold"])
    return metric_names, abs_thr, delta_thr


def _compute_metrics_for_task(task, y_true, y_pred, metric_names, label_list=None):
    """Unified metric computation dispatching to NER or classification."""
    if task == "nlp_ner":
        return compute_ner_metrics(y_true, y_pred, label_list)
    else:
        return compute_cls_metrics(y_true, y_pred, metric_names)


def resolve_hf_cache_dir(data_cfg: dict) -> str | None:
    """
    Resolve Hugging Face cache location for datasets/models.

    Priority:
      1) `data.cache_dir` in config
      2) `HF_HUB_CACHE` env var
      3) `HF_HOME` env var (+ /hub)
      4) shared cache at /mnt/shared/shared_hf_home/hub (if present)
    """
    cfg_cache = data_cfg.get("cache_dir")
    if cfg_cache:
        return cfg_cache

    env_hub_cache = os.environ.get("HF_HUB_CACHE")
    if env_hub_cache:
        return env_hub_cache

    env_hf_home = os.environ.get("HF_HOME")
    if env_hf_home:
        return os.path.join(env_hf_home, "hub")

    if os.path.isdir(SHARED_HF_HUB_CACHE):
        return SHARED_HF_HUB_CACHE

    return None


def configure_hf_cache_env(cache_dir: str | None):
    """Export HF cache env vars so subprocesses/reloads use the same shared cache."""
    if not cache_dir:
        return

    os.environ.setdefault("HF_HUB_CACHE", cache_dir)


def resolve_dataset_cache_dir(data_cfg: dict, model_cache_dir: str | None) -> str | None:
    """
    Resolve dataset cache directory.

    By default, when models use the shared hub cache, datasets are cached in the
    user's global Hugging Face cache to avoid lock/permission contention on shared.
    """
    cfg_dataset_cache = data_cfg.get("dataset_cache_dir")
    if cfg_dataset_cache:
        return cfg_dataset_cache

    env_dataset_cache = os.environ.get("HF_DATASETS_CACHE")
    if env_dataset_cache:
        return env_dataset_cache

    if model_cache_dir == SHARED_HF_HUB_CACHE:
        return os.path.join(os.path.expanduser("~"), ".cache", "huggingface")

    return model_cache_dir


def configure_hf_dataset_env(dataset_cache_dir: str | None):
    """Export datasets cache env so dataset builders use a writable global location."""
    if not dataset_cache_dir:
        return

    os.environ.setdefault("HF_DATASETS_CACHE", dataset_cache_dir)


def run_nlp_ner(cfg, seed=7):
    """Run NER experiment with TIMEGATE budget allocation."""
    set_all_seeds(seed)
    out_root = cfg.get("output_dir", "artifacts/runs")
    run_id = now_ts()
    out_dir = os.path.join(out_root, f"nlp_ner_{run_id}_s{seed}")
    ensure_dir(out_dir)
    snapshot_run_info(out_dir, {"task": "nlp_ner"})

    metric_names, abs_thr, delta_thr = resolve_thresholds(cfg)
    budgets_cfg = cfg.get("budgets", {})
    delta_tau = float(budgets_cfg["delta_tau_hours"])
    plan = plan_time_budget(delta_tau, cfg.get("steps"), budgets_cfg)

    registry = BuildRegistry(cfg.get("build_registry_path", "artifacts/registry/build_states.json"))
    prev_state = registry.latest("nlp_ner", promoted_only=True)
    prev_metrics = prev_state.metrics if prev_state else {}

    tau_label = float(plan.budgets.get("label", 0.0))
    tau_train = float(plan.budgets.get("train", 0.0))
    tau_eval = float(plan.budgets.get("eval", 0.0))
    assert (tau_label + tau_train + tau_eval) <= (delta_tau + 1e-9), "Budget split exceeds Δτ"

    # ── Load data ────────────────────────────────────────────────────────
    data_cfg = cfg.get("data", {})
    model_name = cfg["model"].get("pretrained", "bert-base-uncased")
    cache_dir = resolve_hf_cache_dir(data_cfg)
    dataset_cache_dir = resolve_dataset_cache_dir(data_cfg, cache_dir)
    configure_hf_cache_env(cache_dir)
    configure_hf_dataset_env(dataset_cache_dir)
    if cache_dir:
        print(f"[NER] Model cache: {cache_dir}")
    if dataset_cache_dir:
        print(f"[NER] Dataset cache: {dataset_cache_dir}")

    print(f"[NER] Loading CoNLL-2003 with tokenizer={model_name}...")
    data = load_conll2003(
        tokenizer_name=model_name,
        cache_dir=cache_dir,
        dataset_cache_dir=dataset_cache_dir,
    )
    label_list = data["label_list"]
    num_labels = data["num_labels"]

    # ── Labeling simulation: progressive data reveal ─────────────────────
    scope_cfg = cfg.get("scope", {})
    calib = ScopeCalib(
        labels_per_hour=scope_cfg.get("labels_per_hour", 120),  # NER: ~120 sentences/hour
    )
    cap_labels = label_capacity(tau_label, calib)
    n_train_total = len(data["train_input_ids"])
    n_train = min(cap_labels, n_train_total)
    n_val = len(data["val_input_ids"])

    if n_train <= 0:
        print(f"[NER] Using 0/{n_train_total} training examples (τ_label={tau_label}h)")
        print("[NER] Skipping run: no labeled training examples.")

        result = {
            "task": "nlp_ner",
            "seed": seed,
            "budgets": {
                "tau_label_h": tau_label, "tau_train_h": tau_train,
                "tau_eval_h": tau_eval, "delta_tau_h": delta_tau,
            },
            "metrics_sub": {},
            "metrics_full": {},
            "metric_availability": 0,
            "eval_slice_decisions": [],
            "n_train_labeled": 0,
            "n_train_total": int(n_train_total),
            "epochs_done": 0,
            "steps_done": 0,
            "n_eval_sub": 0,
            "n_eval_full": int(n_val),
            "abs_accept_sub": False,
            "abs_accept_full": False,
            "delta_accept_full": False,
            "promote": False,
            "prev_metrics": prev_metrics,
            "skipped_reason": "no_labeled_training_examples",
            "plan": {
                "feasible": bool(plan.feasible),
                "selected_required": plan.selected_required,
                "selected_optional": plan.selected_optional,
                "total_cost_h": plan.total_cost,
                "delta_tau_h": plan.delta_tau,
            },
        }

        build_state = BuildState(
            task="nlp_ner",
            build_id=os.path.basename(out_dir),
            producer={"pipeline": "experiments.run_nlp", "run_id": run_id, "seed": seed},
            system={"model": cfg.get("model", {}), "train": cfg.get("train", {}), "scope": scope_cfg},
            datasets={"name": "conll2003", "train_used": 0, "val_size": n_val},
            time_window={
                "delta_tau_h": delta_tau, "tau_label_h": tau_label,
                "tau_train_h": tau_train, "tau_eval_h": tau_eval,
            },
            metrics={},
            prev_metrics=prev_metrics,
            promoted=False,
        )
        registry.record(build_state)
        save_json(result, os.path.join(out_dir, "metrics.json"))
        with open(os.path.join(out_dir, "config.resolved.yaml"), "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        print(f"[OK] Wrote results to: {out_dir}")
        return result

    train_input_ids = data["train_input_ids"][:n_train]
    train_attention_mask = data["train_attention_mask"][:n_train]
    train_labels = data["train_labels"][:n_train]

    # Inject label noise to simulate annotator variability
    noise_rate = float(cfg.get("noise", {}).get("label_flip_rate", 0.05))
    rng = np.random.default_rng(seed)
    if noise_rate > 0:
        train_labels = inject_label_noise(train_labels, flip_rate=noise_rate, rng=rng, task="ner")

    print(f"[NER] Using {n_train}/{n_train_total} training examples (τ_label={tau_label}h)")

    # ── Training with time budget ────────────────────────────────────────
    train_cfg = cfg.get("train", {})
    model = build_ner_model(model_name=model_name, num_labels=num_labels, cache_dir=cache_dir)

    max_seconds = tau_train * 3600.0
    device = train_cfg.get("device", "cpu")
    if device == "auto":
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"[NER] Training for max {max_seconds:.0f}s on {device}...")
    model, epochs_done, steps_done = train_nlp_with_time_budget(
        model,
        train_input_ids, train_attention_mask, train_labels,
        lr=float(train_cfg.get("lr", 2e-5)),
        batch_size=int(train_cfg.get("batch_size", 16)),
        max_epochs=int(train_cfg.get("max_epochs", 10)),
        max_seconds=max_seconds,
        device=device,
    )
    print(f"[NER] Training done: {epochs_done} epochs, {steps_done} steps")

    # ── Evaluation ───────────────────────────────────────────────────────
    val_input_ids = data["val_input_ids"]
    val_attention_mask = data["val_attention_mask"]
    val_labels = data["val_labels"]
    n_val = len(val_input_ids)

    # Full evaluation
    y_true_full, y_pred_full = predict_ner(
        model, val_input_ids, val_attention_mask, val_labels,
        batch_size=int(train_cfg.get("eval_batch_size", 32)),
        device=device,
    )
    metrics_full = compute_ner_metrics(y_true_full, y_pred_full, label_list)

    # Partial evaluation (time-bounded subset)
    eval_frac = min(1.0, tau_eval / max(0.01, float(budgets_cfg.get("tau_eval_full_hours", tau_eval))))
    n_eval = max(1, int(eval_frac * n_val))
    y_true_sub = y_true_full[:n_eval]
    y_pred_sub = y_pred_full[:n_eval]
    metrics_sub = compute_ner_metrics(y_true_sub, y_pred_sub, label_list)

    # ── Metric availability M ────────────────────────────────────────────
    eval_slices = cfg.get("eval_slices", [0.1, 0.3, 0.6, 1.0])
    decisions = []
    for frac in eval_slices:
        k = max(1, int(frac * n_val))
        y_t_slice = y_true_full[:k]
        y_p_slice = y_pred_full[:k]
        m_slice = compute_ner_metrics(y_t_slice, y_p_slice, label_list)
        decisions.append(absolute_gate(m_slice, abs_thr))
    M = metric_availability(decisions)

    # ── Gate decisions ───────────────────────────────────────────────────
    abs_accept_sub = gate_abs_timebounded(metrics_sub, abs_thr, plan)
    abs_accept_full = gate_abs_timebounded(metrics_full, abs_thr, plan)
    delta_accept_full = gate_rel_timebounded(prev_metrics, metrics_full, delta_thr, plan)
    promote = bool(abs_accept_full and delta_accept_full and (M == 1))

    # ── Build state & results ────────────────────────────────────────────
    result = {
        "task": "nlp_ner",
        "seed": seed,
        "budgets": {
            "tau_label_h": tau_label, "tau_train_h": tau_train,
            "tau_eval_h": tau_eval, "delta_tau_h": delta_tau,
        },
        "metrics_sub": metrics_sub,
        "metrics_full": metrics_full,
        "metric_availability": int(M),
        "eval_slice_decisions": [bool(d) for d in decisions],
        "n_train_labeled": int(n_train),
        "n_train_total": int(n_train_total),
        "epochs_done": int(epochs_done),
        "steps_done": int(steps_done),
        "n_eval_sub": int(n_eval),
        "n_eval_full": int(n_val),
        "abs_accept_sub": bool(abs_accept_sub),
        "abs_accept_full": bool(abs_accept_full),
        "delta_accept_full": bool(delta_accept_full),
        "promote": promote,
        "prev_metrics": prev_metrics,
        "plan": {
            "feasible": bool(plan.feasible),
            "selected_required": plan.selected_required,
            "selected_optional": plan.selected_optional,
            "total_cost_h": plan.total_cost,
            "delta_tau_h": plan.delta_tau,
        },
    }

    # Record build state
    build_state = BuildState(
        task="nlp_ner",
        build_id=os.path.basename(out_dir),
        producer={"pipeline": "experiments.run_nlp", "run_id": run_id, "seed": seed},
        system={"model": cfg.get("model", {}), "train": train_cfg, "scope": scope_cfg},
        datasets={"name": "conll2003", "train_used": n_train, "val_size": n_val},
        time_window={
            "delta_tau_h": delta_tau, "tau_label_h": tau_label,
            "tau_train_h": tau_train, "tau_eval_h": tau_eval,
        },
        metrics=metrics_full,
        prev_metrics=prev_metrics,
        promoted=promote,
    )
    registry.record(build_state)
    save_json(result, os.path.join(out_dir, "metrics.json"))

    with open(os.path.join(out_dir, "config.resolved.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    print(f"[NER] entity_f1={metrics_full['entity_f1']:.4f}  M={M}  promote={promote}")
    print(f"[OK] Wrote results to: {out_dir}")
    return result


def run_nlp_cls(cfg, seed=7):
    """Run text classification experiment with TIMEGATE budget allocation."""
    set_all_seeds(seed)
    out_root = cfg.get("output_dir", "artifacts/runs")
    run_id = now_ts()
    out_dir = os.path.join(out_root, f"nlp_cls_{run_id}_s{seed}")
    ensure_dir(out_dir)
    snapshot_run_info(out_dir, {"task": "nlp_cls"})

    metric_names, abs_thr, delta_thr = resolve_thresholds(cfg)
    budgets_cfg = cfg.get("budgets", {})
    delta_tau = float(budgets_cfg["delta_tau_hours"])
    plan = plan_time_budget(delta_tau, cfg.get("steps"), budgets_cfg)

    registry = BuildRegistry(cfg.get("build_registry_path", "artifacts/registry/build_states.json"))
    prev_state = registry.latest("nlp_cls", promoted_only=True)
    prev_metrics = prev_state.metrics if prev_state else {}

    tau_label = float(plan.budgets.get("label", 0.0))
    tau_train = float(plan.budgets.get("train", 0.0))
    tau_eval = float(plan.budgets.get("eval", 0.0))
    assert (tau_label + tau_train + tau_eval) <= (delta_tau + 1e-9), "Budget split exceeds Δτ"

    # ── Load data ────────────────────────────────────────────────────────
    data_cfg = cfg.get("data", {})
    model_name = cfg["model"].get("pretrained", "bert-base-uncased")
    cache_dir = resolve_hf_cache_dir(data_cfg)
    dataset_cache_dir = resolve_dataset_cache_dir(data_cfg, cache_dir)
    configure_hf_cache_env(cache_dir)
    configure_hf_dataset_env(dataset_cache_dir)
    if cache_dir:
        print(f"[CLS] Model cache: {cache_dir}")
    if dataset_cache_dir:
        print(f"[CLS] Dataset cache: {dataset_cache_dir}")

    print(f"[CLS] Loading SST-2 with tokenizer={model_name}...")
    data = load_sst2(
        tokenizer_name=model_name,
        cache_dir=cache_dir,
        dataset_cache_dir=dataset_cache_dir,
    )

    # ── Labeling simulation ──────────────────────────────────────────────
    scope_cfg = cfg.get("scope", {})
    calib = ScopeCalib(
        labels_per_hour=scope_cfg.get("labels_per_hour", 1200),  # Classification: ~1200 docs/hour
    )
    cap_labels = label_capacity(tau_label, calib)
    n_train_total = len(data["train_input_ids"])
    n_train = min(cap_labels, n_train_total)
    n_val = len(data["val_input_ids"])

    if n_train <= 0:
        print(f"[CLS] Using 0/{n_train_total} training examples (τ_label={tau_label}h)")
        print("[CLS] Skipping run: no labeled training examples.")

        result = {
            "task": "nlp_cls",
            "seed": seed,
            "budgets": {
                "tau_label_h": tau_label, "tau_train_h": tau_train,
                "tau_eval_h": tau_eval, "delta_tau_h": delta_tau,
            },
            "metrics_sub": {},
            "metrics_full": {},
            "metric_availability": 0,
            "eval_slice_decisions": [],
            "n_train_labeled": 0,
            "n_train_total": int(n_train_total),
            "epochs_done": 0,
            "steps_done": 0,
            "n_eval_sub": 0,
            "n_eval_full": int(n_val),
            "abs_accept_sub": False,
            "abs_accept_full": False,
            "delta_accept_full": False,
            "promote": False,
            "prev_metrics": prev_metrics,
            "skipped_reason": "no_labeled_training_examples",
            "plan": {
                "feasible": bool(plan.feasible),
                "selected_required": plan.selected_required,
                "selected_optional": plan.selected_optional,
                "total_cost_h": plan.total_cost,
                "delta_tau_h": plan.delta_tau,
            },
        }

        build_state = BuildState(
            task="nlp_cls",
            build_id=os.path.basename(out_dir),
            producer={"pipeline": "experiments.run_nlp", "run_id": run_id, "seed": seed},
            system={"model": cfg.get("model", {}), "train": cfg.get("train", {}), "scope": scope_cfg},
            datasets={"name": "sst2", "train_used": 0, "val_size": n_val},
            time_window={
                "delta_tau_h": delta_tau, "tau_label_h": tau_label,
                "tau_train_h": tau_train, "tau_eval_h": tau_eval,
            },
            metrics={},
            prev_metrics=prev_metrics,
            promoted=False,
        )
        registry.record(build_state)
        save_json(result, os.path.join(out_dir, "metrics.json"))
        with open(os.path.join(out_dir, "config.resolved.yaml"), "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        print(f"[OK] Wrote results to: {out_dir}")
        return result

    train_input_ids = data["train_input_ids"][:n_train]
    train_attention_mask = data["train_attention_mask"][:n_train]
    train_labels = data["train_labels"][:n_train]

    # Inject noise
    noise_rate = float(cfg.get("noise", {}).get("label_flip_rate", 0.03))
    rng = np.random.default_rng(seed)
    if noise_rate > 0:
        train_labels = inject_label_noise(train_labels, flip_rate=noise_rate, rng=rng, task="classification")

    print(f"[CLS] Using {n_train}/{n_train_total} training examples (τ_label={tau_label}h)")

    # ── Training ─────────────────────────────────────────────────────────
    train_cfg = cfg.get("train", {})
    model = build_cls_model(model_name=model_name, num_labels=data["num_labels"], cache_dir=cache_dir)

    max_seconds = tau_train * 3600.0
    device = train_cfg.get("device", "cpu")
    if device == "auto":
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"[CLS] Training for max {max_seconds:.0f}s on {device}...")
    model, epochs_done, steps_done = train_nlp_with_time_budget(
        model,
        train_input_ids, train_attention_mask, train_labels,
        lr=float(train_cfg.get("lr", 2e-5)),
        batch_size=int(train_cfg.get("batch_size", 16)),
        max_epochs=int(train_cfg.get("max_epochs", 5)),
        max_seconds=max_seconds,
        device=device,
    )
    print(f"[CLS] Training done: {epochs_done} epochs, {steps_done} steps")

    # ── Evaluation ───────────────────────────────────────────────────────
    val_input_ids = data["val_input_ids"]
    val_attention_mask = data["val_attention_mask"]
    val_labels = data["val_labels"]
    n_val = len(val_input_ids)

    y_pred_full = predict_cls(
        model, val_input_ids, val_attention_mask,
        batch_size=int(train_cfg.get("eval_batch_size", 32)),
        device=device,
    )
    metrics_full = compute_cls_metrics(val_labels, y_pred_full, metric_names)

    # Partial eval
    eval_frac = min(1.0, tau_eval / max(0.01, float(budgets_cfg.get("tau_eval_full_hours", tau_eval))))
    n_eval = max(1, int(eval_frac * n_val))
    metrics_sub = compute_cls_metrics(val_labels[:n_eval], y_pred_full[:n_eval], metric_names)

    # ── Metric availability M ────────────────────────────────────────────
    eval_slices = cfg.get("eval_slices", [0.1, 0.3, 0.6, 1.0])
    decisions = []
    for frac in eval_slices:
        k = max(1, int(frac * n_val))
        m_slice = compute_cls_metrics(val_labels[:k], y_pred_full[:k], metric_names)
        decisions.append(absolute_gate(m_slice, abs_thr))
    M = metric_availability(decisions)

    # ── Gates ────────────────────────────────────────────────────────────
    abs_accept_sub = gate_abs_timebounded(metrics_sub, abs_thr, plan)
    abs_accept_full = gate_abs_timebounded(metrics_full, abs_thr, plan)
    delta_accept_full = gate_rel_timebounded(prev_metrics, metrics_full, delta_thr, plan)
    promote = bool(abs_accept_full and delta_accept_full and (M == 1))

    result = {
        "task": "nlp_cls",
        "seed": seed,
        "budgets": {
            "tau_label_h": tau_label, "tau_train_h": tau_train,
            "tau_eval_h": tau_eval, "delta_tau_h": delta_tau,
        },
        "metrics_sub": metrics_sub,
        "metrics_full": metrics_full,
        "metric_availability": int(M),
        "eval_slice_decisions": [bool(d) for d in decisions],
        "n_train_labeled": int(n_train),
        "n_train_total": int(n_train_total),
        "epochs_done": int(epochs_done),
        "steps_done": int(steps_done),
        "n_eval_sub": int(n_eval),
        "n_eval_full": int(n_val),
        "abs_accept_sub": bool(abs_accept_sub),
        "abs_accept_full": bool(abs_accept_full),
        "delta_accept_full": bool(delta_accept_full),
        "promote": promote,
        "prev_metrics": prev_metrics,
        "plan": {
            "feasible": bool(plan.feasible),
            "selected_required": plan.selected_required,
            "selected_optional": plan.selected_optional,
            "total_cost_h": plan.total_cost,
            "delta_tau_h": plan.delta_tau,
        },
    }

    build_state = BuildState(
        task="nlp_cls",
        build_id=os.path.basename(out_dir),
        producer={"pipeline": "experiments.run_nlp", "run_id": run_id, "seed": seed},
        system={"model": cfg.get("model", {}), "train": train_cfg, "scope": scope_cfg},
        datasets={"name": "sst2", "train_used": n_train, "val_size": n_val},
        time_window={
            "delta_tau_h": delta_tau, "tau_label_h": tau_label,
            "tau_train_h": tau_train, "tau_eval_h": tau_eval,
        },
        metrics=metrics_full,
        prev_metrics=prev_metrics,
        promoted=promote,
    )
    registry.record(build_state)
    save_json(result, os.path.join(out_dir, "metrics.json"))

    with open(os.path.join(out_dir, "config.resolved.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    primary_metric = metric_names[0]
    print(f"[CLS] {primary_metric}={metrics_full[primary_metric]:.4f}  M={M}  promote={promote}")
    print(f"[OK] Wrote results to: {out_dir}")
    return result


def run(cfg, seed=7):
    task = cfg["task"]
    if task == "nlp_ner":
        return run_nlp_ner(cfg, seed)
    elif task == "nlp_cls":
        return run_nlp_cls(cfg, seed)
    else:
        raise ValueError(f"Unknown NLP task: {task}. Use 'nlp_ner' or 'nlp_cls'.")


def main():
    ap = argparse.ArgumentParser(description="TIMEGATE-NLP experiment runner")
    ap.add_argument("--config", required=True, help="Path to YAML config")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    run(cfg, seed=args.seed)


if __name__ == "__main__":
    main()
