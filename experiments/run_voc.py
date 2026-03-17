"""
TIMEGATE-VOC experiment runner.

Supports tasks:
  - voc_detection:   Pascal VOC 2012 object detection (mAP@0.50, box IoU)
  - voc_segmentation: Pascal VOC 2012 semantic segmentation (mIoU)

Usage:
  PYTHONPATH=src python -m experiments.run_voc --config configs/voc_detection_baseline.yaml --seed 7
  PYTHONPATH=src python -m experiments.run_voc --config configs/voc_segmentation_baseline.yaml --seed 7
"""

from __future__ import annotations

import argparse
import csv
import os

import yaml

from core.build_state import BuildRegistry, BuildState
from core.datasets_voc import (
    VOC_NUM_CLASSES,
    VOCDetectionDataset,
    VOCSegmentationDataset,
    detection_collate_fn,
    segmentation_collate_fn,
    subset_dataset,
)
from core.gates import (
    absolute_gate,
    gate_abs_timebounded,
    gate_rel_timebounded,
    metric_availability,
)
from core.metrics_voc import compute_detection_metrics, compute_segmentation_metrics
from core.models_voc import (
    build_detection_model,
    build_segmentation_model,
    predict_detection,
    predict_segmentation,
    train_detection_with_time_budget,
    train_segmentation_with_time_budget,
)
from core.scope import ScopeCalib, eval_capacity, label_capacity
from core.time_budget import plan_time_budget
from core.utils import ensure_dir, now_ts, save_json, set_all_seeds, snapshot_run_info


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


def _resolve_device(train_cfg: dict) -> str:
    device = train_cfg.get("device", "cpu")
    if device == "auto":
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
    return device


def _write_outputs(out_dir: str, cfg: dict, result: dict) -> None:
    with open(os.path.join(out_dir, "config.resolved.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    flat = {}
    for key, val in result.items():
        if isinstance(val, dict):
            for kk, vv in val.items():
                flat[f"{key}.{kk}"] = vv
        else:
            flat[key] = val
    with open(os.path.join(out_dir, "metrics.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(list(flat.keys()))
        w.writerow([flat[k] for k in flat.keys()])
    save_json(result, os.path.join(out_dir, "metrics.json"))


def _finalize_and_record(
    cfg: dict,
    out_dir: str,
    run_id: str,
    seed: int,
    result: dict,
    plan,
    abs_thr: dict,
    delta_thr: dict,
    prev_metrics: dict,
    dataset_info: dict,
):
    abs_accept_sub = gate_abs_timebounded(result["metrics_sub"], abs_thr, plan)
    abs_accept_full = gate_abs_timebounded(result["metrics_full"], abs_thr, plan)
    delta_accept_full = gate_rel_timebounded(prev_metrics, result["metrics_full"], delta_thr, plan)
    promote = bool(abs_accept_full and delta_accept_full and (result["metric_availability"] == 1))

    plan_info = {
        "feasible": bool(plan.feasible),
        "selected_required": plan.selected_required,
        "selected_optional": plan.selected_optional,
        "total_cost_h": plan.total_cost,
        "required_cost_h": plan.required_cost,
        "optional_cost_h": plan.optional_cost,
        "delta_tau_h": plan.delta_tau,
    }
    result.update(
        {
            "abs_accept_sub": bool(abs_accept_sub),
            "abs_accept_full": bool(abs_accept_full),
            "delta_accept_full": bool(delta_accept_full),
            "promote": promote,
            "plan": plan_info,
            "prev_metrics": prev_metrics,
        }
    )

    registry = BuildRegistry(cfg.get("build_registry_path", "artifacts/registry/build_states.json"))
    build_state = BuildState(
        task=cfg["task"],
        build_id=os.path.basename(out_dir),
        producer={"pipeline": "experiments.run_voc", "run_id": run_id, "seed": seed},
        system={"model": cfg.get("model", {}), "train": cfg.get("train", {}), "scope": cfg.get("scope", {})},
        datasets=dataset_info,
        time_window={
            "delta_tau_h": result["budgets"]["delta_tau_h"],
            "tau_label_h": result["budgets"]["tau_label_h"],
            "tau_train_h": result["budgets"]["tau_train_h"],
            "tau_eval_h": result["budgets"]["tau_eval_h"],
            "plan_cost_h": plan.total_cost,
            "plan_feasible": plan.feasible,
            "selected_required": plan.selected_required,
            "selected_optional": plan.selected_optional,
        },
        metrics=result["metrics_full"],
        prev_metrics=prev_metrics,
        promoted=promote,
    )
    registry.record(build_state)

    _write_outputs(out_dir, cfg, result)
    print(f"[OK] Wrote results to: {out_dir}")
    return result


def _empty_result(task: str, seed: int, tau_label: float, tau_train: float, tau_eval: float, delta_tau: float):
    return {
        "task": task,
        "seed": seed,
        "budgets": {
            "tau_label_h": tau_label,
            "tau_train_h": tau_train,
            "tau_eval_h": tau_eval,
            "delta_tau_h": delta_tau,
        },
        "metrics_sub": {},
        "metrics_full": {},
        "metric_availability": 0,
    }


def run_voc_detection(cfg: dict, seed: int = 7):
    set_all_seeds(seed)
    out_root = cfg.get("output_dir", "artifacts/runs")
    run_id = now_ts()
    out_dir = os.path.join(out_root, f"voc_detection_{run_id}_s{seed}")
    ensure_dir(out_dir)
    snapshot_run_info(out_dir, {"task": "voc_detection"})

    metric_names, abs_thr, delta_thr = resolve_thresholds(cfg)
    budgets_cfg = cfg.get("budgets", {})
    delta_tau = float(budgets_cfg["delta_tau_hours"])
    plan = plan_time_budget(delta_tau, cfg.get("steps"), budgets_cfg)

    tau_label = float(plan.budgets.get("label", budgets_cfg.get("tau_label_hours", 0.0)))
    tau_train = float(plan.budgets.get("train", budgets_cfg.get("tau_train_hours", 0.0)))
    tau_eval = float(plan.budgets.get("eval", budgets_cfg.get("tau_eval_hours", 0.0)))
    assert (tau_label + tau_train + tau_eval) <= delta_tau + 1e-9, "Budget split exceeds Δτ"

    registry = BuildRegistry(cfg.get("build_registry_path", "artifacts/registry/build_states.json"))
    prev_state = registry.latest("voc_detection", promoted_only=True)
    prev_metrics = prev_state.metrics if prev_state else {}

    scope_cfg = cfg.get("scope", {})
    calib = ScopeCalib(
        labels_per_hour=float(scope_cfg.get("labels_per_hour", 45)),
        eval_samples_per_sec=float(scope_cfg.get("eval_samples_per_sec", 20)),
    )

    data_cfg = cfg.get("data", {})
    try:
        train_ds = VOCDetectionDataset(
            root=data_cfg["data_root"],
            year=str(data_cfg.get("year", "2012")),
            image_set=data_cfg.get("train_split", "train"),
            download=bool(data_cfg.get("download", False)),
            include_difficult=bool(data_cfg.get("include_difficult_train", False)),
        )
        val_ds = VOCDetectionDataset(
            root=data_cfg["data_root"],
            year=str(data_cfg.get("year", "2012")),
            image_set=data_cfg.get("val_split", "val"),
            download=bool(data_cfg.get("download", False)),
            include_difficult=bool(data_cfg.get("include_difficult_eval", False)),
        )
    except Exception as e:
        raise RuntimeError(
            "Failed to load Pascal VOC detection dataset. "
            "Set `data.download: true` or place VOC under `data.data_root`."
        ) from e

    n_train_total = len(train_ds)
    n_val_total = len(val_ds)
    n_train = min(label_capacity(tau_label, calib), n_train_total)
    val_ds = subset_dataset(val_ds, data_cfg.get("max_val_samples"), seed + 1)
    n_val_used = len(val_ds)

    if n_train <= 0:
        result = _empty_result("voc_detection", seed, tau_label, tau_train, tau_eval, delta_tau)
        result.update(
            {
                "n_train_labeled": 0,
                "n_train_total": int(n_train_total),
                "n_eval_full": int(n_val_used),
                "epochs_done": 0,
                "steps_done": 0,
                "n_eval_sub": 0,
                "skipped_reason": "no_labeled_training_examples",
            }
        )
        dataset_info = {
            "name": "pascal_voc_2012_detection",
            "year": str(data_cfg.get("year", "2012")),
            "train_split": data_cfg.get("train_split", "train"),
            "val_split": data_cfg.get("val_split", "val"),
            "train_total": int(n_train_total),
            "train_used": 0,
            "val_total": int(n_val_total),
            "val_used": int(n_val_used),
        }
        return _finalize_and_record(
            cfg,
            out_dir,
            run_id,
            seed,
            result,
            plan,
            abs_thr,
            delta_thr,
            prev_metrics,
            dataset_info,
        )

    train_ds = subset_dataset(train_ds, n_train, seed)
    train_cfg = cfg.get("train", {})

    import torch
    from torch.utils.data import DataLoader

    train_loader = DataLoader(
        train_ds,
        batch_size=int(train_cfg.get("batch_size", 2)),
        shuffle=True,
        num_workers=int(train_cfg.get("num_workers", 2)),
        collate_fn=detection_collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(train_cfg.get("eval_batch_size", train_cfg.get("batch_size", 2))),
        shuffle=False,
        num_workers=int(train_cfg.get("num_workers", 2)),
        collate_fn=detection_collate_fn,
    )

    model = build_detection_model(
        num_classes=VOC_NUM_CLASSES,
        model_name=cfg.get("model", {}).get("name", "fasterrcnn_mobilenet_v3_large_320_fpn"),
    )
    device = _resolve_device(train_cfg)
    max_seconds = min(float(scope_cfg.get("train_max_seconds", tau_train * 3600.0)), tau_train * 3600.0)
    print(f"[VOC-DET] Training for max {max_seconds:.0f}s on {device} with {len(train_ds)}/{n_train_total} images...")
    model, epochs_done, steps_done = train_detection_with_time_budget(
        model=model,
        train_loader=train_loader,
        lr=float(train_cfg.get("lr", 2.0e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1.0e-4)),
        max_epochs=int(train_cfg.get("max_epochs", 12)),
        max_seconds=max_seconds,
        device=device,
    )

    preds_full, gts_full = predict_detection(model, val_loader, device=device, max_samples=None)
    n_eval_full = len(preds_full)
    if n_eval_full == 0:
        result = _empty_result("voc_detection", seed, tau_label, tau_train, tau_eval, delta_tau)
        result.update(
            {
                "n_train_labeled": int(len(train_ds)),
                "n_train_total": int(n_train_total),
                "n_eval_sub": 0,
                "n_eval_full": 0,
                "epochs_done": int(epochs_done),
                "steps_done": int(steps_done),
                "skipped_reason": "no_eval_samples",
            }
        )
        dataset_info = {
            "name": "pascal_voc_2012_detection",
            "year": str(data_cfg.get("year", "2012")),
            "train_split": data_cfg.get("train_split", "train"),
            "val_split": data_cfg.get("val_split", "val"),
            "train_total": int(n_train_total),
            "train_used": int(len(train_ds)),
            "val_total": int(n_val_total),
            "val_used": int(n_val_used),
        }
        return _finalize_and_record(
            cfg,
            out_dir,
            run_id,
            seed,
            result,
            plan,
            abs_thr,
            delta_thr,
            prev_metrics,
            dataset_info,
        )

    eval_sub_n = min(max(1, eval_capacity(tau_eval * 3600.0, calib, vision=True)), n_eval_full)
    metrics_sub = compute_detection_metrics(
        predictions=preds_full[:eval_sub_n],
        targets=gts_full[:eval_sub_n],
        metric_names=metric_names,
        num_classes=VOC_NUM_CLASSES,
    )
    metrics_full = compute_detection_metrics(
        predictions=preds_full,
        targets=gts_full,
        metric_names=metric_names,
        num_classes=VOC_NUM_CLASSES,
    )

    decisions = []
    for frac in (0.3, 0.6, 1.0):
        k = max(1, int(frac * n_eval_full))
        m_slice = compute_detection_metrics(
            predictions=preds_full[:k],
            targets=gts_full[:k],
            metric_names=metric_names,
            num_classes=VOC_NUM_CLASSES,
        )
        decisions.append(absolute_gate(m_slice, abs_thr))
    M = metric_availability(decisions)

    result = {
        "task": "voc_detection",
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
        "n_train_labeled": int(len(train_ds)),
        "n_train_total": int(n_train_total),
        "n_eval_sub": int(eval_sub_n),
        "n_eval_full": int(n_eval_full),
        "epochs_done": int(epochs_done),
        "steps_done": int(steps_done),
    }

    dataset_info = {
        "name": "pascal_voc_2012_detection",
        "year": str(data_cfg.get("year", "2012")),
        "train_split": data_cfg.get("train_split", "train"),
        "val_split": data_cfg.get("val_split", "val"),
        "train_total": int(n_train_total),
        "train_used": int(len(train_ds)),
        "val_total": int(n_val_total),
        "val_used": int(n_val_used),
    }
    return _finalize_and_record(
        cfg,
        out_dir,
        run_id,
        seed,
        result,
        plan,
        abs_thr,
        delta_thr,
        prev_metrics,
        dataset_info,
    )


def run_voc_segmentation(cfg: dict, seed: int = 7):
    set_all_seeds(seed)
    out_root = cfg.get("output_dir", "artifacts/runs")
    run_id = now_ts()
    out_dir = os.path.join(out_root, f"voc_segmentation_{run_id}_s{seed}")
    ensure_dir(out_dir)
    snapshot_run_info(out_dir, {"task": "voc_segmentation"})

    metric_names, abs_thr, delta_thr = resolve_thresholds(cfg)
    budgets_cfg = cfg.get("budgets", {})
    delta_tau = float(budgets_cfg["delta_tau_hours"])
    plan = plan_time_budget(delta_tau, cfg.get("steps"), budgets_cfg)

    tau_label = float(plan.budgets.get("label", budgets_cfg.get("tau_label_hours", 0.0)))
    tau_train = float(plan.budgets.get("train", budgets_cfg.get("tau_train_hours", 0.0)))
    tau_eval = float(plan.budgets.get("eval", budgets_cfg.get("tau_eval_hours", 0.0)))
    assert (tau_label + tau_train + tau_eval) <= delta_tau + 1e-9, "Budget split exceeds Δτ"

    registry = BuildRegistry(cfg.get("build_registry_path", "artifacts/registry/build_states.json"))
    prev_state = registry.latest("voc_segmentation", promoted_only=True)
    prev_metrics = prev_state.metrics if prev_state else {}

    scope_cfg = cfg.get("scope", {})
    calib = ScopeCalib(
        labels_per_hour=float(scope_cfg.get("labels_per_hour", 45)),
        eval_samples_per_sec=float(scope_cfg.get("eval_samples_per_sec", 40)),
    )

    data_cfg = cfg.get("data", {})
    try:
        train_ds = VOCSegmentationDataset(
            root=data_cfg["data_root"],
            year=str(data_cfg.get("year", "2012")),
            image_set=data_cfg.get("train_split", "train"),
            download=bool(data_cfg.get("download", False)),
            image_size=int(data_cfg.get("img_size", 320)),
        )
        val_ds = VOCSegmentationDataset(
            root=data_cfg["data_root"],
            year=str(data_cfg.get("year", "2012")),
            image_set=data_cfg.get("val_split", "val"),
            download=bool(data_cfg.get("download", False)),
            image_size=int(data_cfg.get("img_size", 320)),
        )
    except Exception as e:
        raise RuntimeError(
            "Failed to load Pascal VOC segmentation dataset. "
            "Set `data.download: true` or place VOC under `data.data_root`."
        ) from e

    n_train_total = len(train_ds)
    n_val_total = len(val_ds)
    n_train = min(label_capacity(tau_label, calib), n_train_total)
    val_ds = subset_dataset(val_ds, data_cfg.get("max_val_samples"), seed + 2)
    n_val_used = len(val_ds)

    if n_train <= 0:
        result = _empty_result("voc_segmentation", seed, tau_label, tau_train, tau_eval, delta_tau)
        result.update(
            {
                "n_train_labeled": 0,
                "n_train_total": int(n_train_total),
                "n_eval_sub": 0,
                "n_eval_full": int(n_val_used),
                "epochs_done": 0,
                "steps_done": 0,
                "skipped_reason": "no_labeled_training_examples",
            }
        )
        dataset_info = {
            "name": "pascal_voc_2012_segmentation",
            "year": str(data_cfg.get("year", "2012")),
            "train_split": data_cfg.get("train_split", "train"),
            "val_split": data_cfg.get("val_split", "val"),
            "img_size": int(data_cfg.get("img_size", 320)),
            "train_total": int(n_train_total),
            "train_used": 0,
            "val_total": int(n_val_total),
            "val_used": int(n_val_used),
        }
        return _finalize_and_record(
            cfg,
            out_dir,
            run_id,
            seed,
            result,
            plan,
            abs_thr,
            delta_thr,
            prev_metrics,
            dataset_info,
        )

    train_ds = subset_dataset(train_ds, n_train, seed)
    train_cfg = cfg.get("train", {})

    from torch.utils.data import DataLoader

    train_loader = DataLoader(
        train_ds,
        batch_size=int(train_cfg.get("batch_size", 4)),
        shuffle=True,
        num_workers=int(train_cfg.get("num_workers", 2)),
        collate_fn=segmentation_collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(train_cfg.get("eval_batch_size", train_cfg.get("batch_size", 4))),
        shuffle=False,
        num_workers=int(train_cfg.get("num_workers", 2)),
        collate_fn=segmentation_collate_fn,
    )

    device = _resolve_device(train_cfg)
    max_seconds = min(float(scope_cfg.get("train_max_seconds", tau_train * 3600.0)), tau_train * 3600.0)
    model = build_segmentation_model(
        num_classes=int(cfg.get("model", {}).get("num_classes", VOC_NUM_CLASSES)),
        model_name=cfg.get("model", {}).get("name", "fcn_resnet50"),
    )
    print(f"[VOC-SEG] Training for max {max_seconds:.0f}s on {device} with {len(train_ds)}/{n_train_total} images...")
    model, epochs_done, steps_done = train_segmentation_with_time_budget(
        model=model,
        train_loader=train_loader,
        lr=float(train_cfg.get("lr", 2.0e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1.0e-4)),
        max_epochs=int(train_cfg.get("max_epochs", 20)),
        max_seconds=max_seconds,
        device=device,
        ignore_index=int(cfg.get("model", {}).get("ignore_index", 255)),
    )

    preds_full, masks_full = predict_segmentation(model, val_loader, device=device, max_samples=None)
    n_eval_full = int(preds_full.shape[0])
    if n_eval_full == 0:
        result = _empty_result("voc_segmentation", seed, tau_label, tau_train, tau_eval, delta_tau)
        result.update(
            {
                "n_train_labeled": int(len(train_ds)),
                "n_train_total": int(n_train_total),
                "n_eval_sub": 0,
                "n_eval_full": 0,
                "epochs_done": int(epochs_done),
                "steps_done": int(steps_done),
                "skipped_reason": "no_eval_samples",
            }
        )
        dataset_info = {
            "name": "pascal_voc_2012_segmentation",
            "year": str(data_cfg.get("year", "2012")),
            "train_split": data_cfg.get("train_split", "train"),
            "val_split": data_cfg.get("val_split", "val"),
            "img_size": int(data_cfg.get("img_size", 320)),
            "train_total": int(n_train_total),
            "train_used": int(len(train_ds)),
            "val_total": int(n_val_total),
            "val_used": int(n_val_used),
        }
        return _finalize_and_record(
            cfg,
            out_dir,
            run_id,
            seed,
            result,
            plan,
            abs_thr,
            delta_thr,
            prev_metrics,
            dataset_info,
        )

    eval_sub_n = min(max(1, eval_capacity(tau_eval * 3600.0, calib, vision=True)), n_eval_full)
    metrics_sub = compute_segmentation_metrics(
        pred_masks=preds_full[:eval_sub_n],
        true_masks=masks_full[:eval_sub_n],
        metric_names=metric_names,
        num_classes=int(cfg.get("model", {}).get("num_classes", VOC_NUM_CLASSES)),
        ignore_index=int(cfg.get("model", {}).get("ignore_index", 255)),
    )
    metrics_full = compute_segmentation_metrics(
        pred_masks=preds_full,
        true_masks=masks_full,
        metric_names=metric_names,
        num_classes=int(cfg.get("model", {}).get("num_classes", VOC_NUM_CLASSES)),
        ignore_index=int(cfg.get("model", {}).get("ignore_index", 255)),
    )

    decisions = []
    for frac in (0.3, 0.6, 1.0):
        k = max(1, int(frac * n_eval_full))
        m_slice = compute_segmentation_metrics(
            pred_masks=preds_full[:k],
            true_masks=masks_full[:k],
            metric_names=metric_names,
            num_classes=int(cfg.get("model", {}).get("num_classes", VOC_NUM_CLASSES)),
            ignore_index=int(cfg.get("model", {}).get("ignore_index", 255)),
        )
        decisions.append(absolute_gate(m_slice, abs_thr))
    M = metric_availability(decisions)

    result = {
        "task": "voc_segmentation",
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
        "n_train_labeled": int(len(train_ds)),
        "n_train_total": int(n_train_total),
        "n_eval_sub": int(eval_sub_n),
        "n_eval_full": int(n_eval_full),
        "epochs_done": int(epochs_done),
        "steps_done": int(steps_done),
    }

    dataset_info = {
        "name": "pascal_voc_2012_segmentation",
        "year": str(data_cfg.get("year", "2012")),
        "train_split": data_cfg.get("train_split", "train"),
        "val_split": data_cfg.get("val_split", "val"),
        "img_size": int(data_cfg.get("img_size", 320)),
        "train_total": int(n_train_total),
        "train_used": int(len(train_ds)),
        "val_total": int(n_val_total),
        "val_used": int(n_val_used),
    }
    return _finalize_and_record(
        cfg,
        out_dir,
        run_id,
        seed,
        result,
        plan,
        abs_thr,
        delta_thr,
        prev_metrics,
        dataset_info,
    )


def run(cfg: dict, seed: int = 7):
    task = cfg.get("task")
    if task == "voc_detection":
        return run_voc_detection(cfg, seed=seed)
    if task == "voc_segmentation":
        return run_voc_segmentation(cfg, seed=seed)
    raise ValueError(f"Unsupported task for run_voc.py: {task}")


def main():
    ap = argparse.ArgumentParser(description="TIMEGATE-VOC runner")
    ap.add_argument("--config", required=True, help="Path to YAML config")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    run(cfg, seed=args.seed)


if __name__ == "__main__":
    main()

