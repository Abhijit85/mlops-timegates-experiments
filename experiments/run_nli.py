from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import yaml

# Make module execution work without requiring PYTHONPATH=src.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from core.build_state import BuildRegistry, BuildState
from core.gates import absolute_gate, gate_abs_timebounded, gate_rel_timebounded, metric_availability
from core.metrics_nlp import compute_cls_metrics
from core.models_nlp import build_cls_model, predict_cls, train_nlp_with_time_budget
from core.scope import ScopeCalib, label_capacity
from core.time_budget import plan_time_budget
from core.utils import ensure_dir, now_ts, save_json, set_all_seeds, snapshot_run_info

try:
    import torch
    from datasets import load_dataset
    from transformers import AutoTokenizer

    HAS_HF = True
except ImportError:  # pragma: no cover - exercised via runtime guard
    HAS_HF = False


def _resolve_thresholds(cfg: dict):
    abs_thr, delta_thr, metric_names = {}, {}, []
    for metric_cfg in cfg["gates"]["metrics"]:
        name = metric_cfg["name"]
        metric_names.append(name)
        if "absolute_threshold" in metric_cfg:
            abs_thr[name] = float(metric_cfg["absolute_threshold"])
        if "delta_threshold" in metric_cfg:
            delta_thr[name] = float(metric_cfg["delta_threshold"])
    return metric_names, abs_thr, delta_thr


def load_rte(tokenizer_name: str = "bert-base-uncased", max_length: int = 128, cache_dir: str | None = None):
    if not HAS_HF:
        raise RuntimeError("Install `datasets`, `transformers`, and `torch` to run the NLI experiment.")

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, cache_dir=cache_dir)
    dataset = load_dataset("glue", "rte", cache_dir=cache_dir)

    def _tokenize(batch):
        return tokenizer(
            batch["sentence1"],
            batch["sentence2"],
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )

    tokenized = dataset.map(_tokenize, batched=True)

    def _pack(split):
        return {
            "input_ids": np.asarray(split["input_ids"]),
            "attention_mask": np.asarray(split["attention_mask"]),
            "labels": np.asarray(split["label"]),
        }

    train_split = _pack(tokenized["train"])
    val_split = _pack(tokenized["validation"])
    return {
        "train_input_ids": train_split["input_ids"],
        "train_attention_mask": train_split["attention_mask"],
        "train_labels": train_split["labels"],
        "val_input_ids": val_split["input_ids"],
        "val_attention_mask": val_split["attention_mask"],
        "val_labels": val_split["labels"],
        "num_labels": 2,
    }


def inject_binary_noise(labels: np.ndarray, flip_rate: float, rng: np.random.Generator) -> np.ndarray:
    noisy = labels.copy()
    flip_mask = rng.random(len(noisy)) < flip_rate
    noisy[flip_mask] = 1 - noisy[flip_mask]
    return noisy


def _majority_predictor(train_labels: np.ndarray):
    majority = int(np.bincount(train_labels).argmax())

    class MajorityPredictor:
        def __init__(self, label: int):
            self.label = label

        def predict(self, input_ids: np.ndarray) -> np.ndarray:
            return np.full(shape=(len(input_ids),), fill_value=self.label, dtype=int)

    return MajorityPredictor(majority)


def run_nli(cfg: dict, seed: int = 7) -> dict:
    set_all_seeds(seed)
    out_root = cfg.get("output_dir", "artifacts/runs")
    run_id = now_ts()
    session_dir = os.environ.get("RUNS_SESSION_DIR", f"session_{run_id}")
    session_root = os.path.join(out_root, session_dir)
    ensure_dir(session_root)
    out_dir = os.path.join(session_root, f"nlp_nli_{run_id}_s{seed}")
    ensure_dir(out_dir)
    snapshot_run_info(out_dir, {"task": "nlp_nli"})

    budgets_cfg = cfg.get("budgets", {})
    delta_tau = float(budgets_cfg["delta_tau_hours"])
    plan = plan_time_budget(delta_tau, cfg.get("steps"), budgets_cfg)
    tau_label = float(plan.budgets.get("label", 0.0))
    tau_train = float(plan.budgets.get("train", 0.0))
    tau_eval = float(plan.budgets.get("eval", 0.0))

    metric_names, abs_thr, delta_thr = _resolve_thresholds(cfg)
    registry = BuildRegistry(cfg.get("build_registry_path", "artifacts/registry/build_states.json"))
    prev_state = registry.latest("nlp_nli", promoted_only=True)
    prev_metrics = prev_state.metrics if prev_state else {}

    data_cfg = cfg.get("data", {})
    model_name = cfg["model"].get("pretrained", "bert-base-uncased")
    data = load_rte(
        tokenizer_name=model_name,
        max_length=int(data_cfg.get("max_length", 128)),
        cache_dir=data_cfg.get("cache_dir"),
    )

    scope_cfg = cfg.get("scope", {})
    calib = ScopeCalib(labels_per_hour=float(scope_cfg.get("labels_per_hour", 300)))
    n_train_total = len(data["train_labels"])
    n_train = min(label_capacity(tau_label, calib), n_train_total)

    train_input_ids = data["train_input_ids"][:n_train]
    train_attention_mask = data["train_attention_mask"][:n_train]
    train_labels = data["train_labels"][:n_train]
    noise_rate = float(cfg.get("noise", {}).get("label_flip_rate", 0.03))
    if noise_rate > 0 and n_train > 0:
        train_labels = inject_binary_noise(train_labels, noise_rate, np.random.default_rng(seed))

    train_cfg = cfg.get("train", {})
    device = train_cfg.get("device", "cpu")
    if device == "auto":
        device = "cuda" if HAS_HF and torch.cuda.is_available() else "cpu"

    if n_train >= 2 and np.unique(train_labels).size >= 2 and tau_train > 0:
        model = build_cls_model(model_name=model_name, num_labels=data["num_labels"], cache_dir=data_cfg.get("cache_dir"))
        model, epochs_done, steps_done = train_nlp_with_time_budget(
            model,
            train_input_ids,
            train_attention_mask,
            train_labels,
            lr=float(train_cfg.get("lr", 2e-5)),
            batch_size=int(train_cfg.get("batch_size", 16)),
            max_epochs=int(train_cfg.get("max_epochs", 5)),
            max_seconds=tau_train * 3600.0,
            device=device,
        )
        y_pred_full = predict_cls(
            model,
            data["val_input_ids"],
            data["val_attention_mask"],
            batch_size=int(train_cfg.get("eval_batch_size", 32)),
            device=device,
        )
    else:
        predictor = _majority_predictor(data["train_labels"])
        epochs_done, steps_done = 0, 0
        y_pred_full = predictor.predict(data["val_input_ids"])

    val_labels = data["val_labels"]
    metrics_full = compute_cls_metrics(val_labels, y_pred_full, metric_names)

    eval_slices = cfg.get("eval_slices", cfg.get("metric_slices", [0.1, 0.3, 0.6, 1.0]))
    eval_slices = sorted({min(1.0, max(0.0, float(frac))) for frac in eval_slices})
    decisions = []
    for frac in eval_slices:
        k = max(1, int(frac * len(val_labels)))
        slice_metrics = compute_cls_metrics(val_labels[:k], y_pred_full[:k], metric_names)
        decisions.append(absolute_gate(slice_metrics, abs_thr))
    M = metric_availability(decisions)

    full_eval_hours = max(float(budgets_cfg.get("tau_eval_full_hours", 0.1)), 1e-9)
    n_eval = max(1, min(len(val_labels), int((tau_eval / full_eval_hours) * len(val_labels))))
    metrics_sub = compute_cls_metrics(val_labels[:n_eval], y_pred_full[:n_eval], metric_names)

    abs_accept_sub = gate_abs_timebounded(metrics_sub, abs_thr, plan)
    abs_accept_full = gate_abs_timebounded(metrics_full, abs_thr, plan)
    delta_accept = gate_rel_timebounded(prev_metrics, metrics_full, delta_thr, plan)
    promote = bool(abs_accept_full and delta_accept and (M == 1))

    result = {
        "task": "nlp_nli",
        "seed": seed,
        "budgets": {
            "tau_label_h": tau_label,
            "tau_train_h": tau_train,
            "tau_eval_h": tau_eval,
            "delta_tau_h": delta_tau,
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
        "n_eval_full": int(len(val_labels)),
        "abs_accept_sub": bool(abs_accept_sub),
        "abs_accept_full": bool(abs_accept_full),
        "delta_accept_full": bool(delta_accept),
        "promote": promote,
        "prev_metrics": prev_metrics,
        "plan": {
            "feasible": bool(plan.feasible),
            "total_cost_h": plan.total_cost,
            "delta_tau_h": plan.delta_tau,
        },
    }

    build_state = BuildState(
        task="nlp_nli",
        build_id=os.path.basename(out_dir),
        producer={"pipeline": "experiments.run_nli", "run_id": run_id, "seed": seed},
        system={"model": cfg.get("model", {}), "train": train_cfg, "scope": scope_cfg},
        datasets={"name": "rte", "train_used": int(n_train), "val_size": int(len(val_labels))},
        time_window={
            "delta_tau_h": delta_tau,
            "tau_label_h": tau_label,
            "tau_train_h": tau_train,
            "tau_eval_h": tau_eval,
        },
        metrics=metrics_full,
        prev_metrics=prev_metrics,
        promoted=promote,
    )
    registry.record(build_state)
    save_json(result, os.path.join(out_dir, "metrics.json"))

    with open(os.path.join(out_dir, "config.resolved.yaml"), "w", encoding="utf-8") as handle:
        yaml.safe_dump(cfg, handle, sort_keys=False)
    return result


def main():
    parser = argparse.ArgumentParser(description="TIMEGATE NLI runner")
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    with open(args.config, "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    run_nli(cfg, seed=args.seed)


if __name__ == "__main__":
    main()
