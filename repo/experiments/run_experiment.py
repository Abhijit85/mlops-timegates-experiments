
import argparse, os, yaml, csv, numpy as np

from core.utils import set_all_seeds, ensure_dir, save_json, now_ts, snapshot_run_info
from core.metrics import compute_metrics
from core.gates import absolute_gate, metric_availability, gate_abs_timebounded, gate_rel_timebounded
from core.scope import ScopeCalib, label_capacity, train_iterations, eval_capacity
from core.datasets import load_tabular, load_vision_data
from core.models_tabular import build_tabular_model, fit_tabular_with_budget
from core.models_vision import build_resnet, train_with_time_budget, predict_logits
from core.time_budget import plan_time_budget
from core.build_state import BuildRegistry, BuildState

def resolve_thresholds(cfg):
    abs_thr, delta_thr, metric_names = {}, {}, []
    for m in cfg["gates"]["metrics"]:
        name = m["name"]
        metric_names.append(name)
        if "absolute_threshold" in m: abs_thr[name] = float(m["absolute_threshold"])
        if "delta_threshold" in m:    delta_thr[name] = float(m["delta_threshold"])
    return metric_names, abs_thr, delta_thr

def run(cfg, seed=7):
    set_all_seeds(seed)
    out_root = cfg.get("output_dir", "artifacts/runs")
    run_id = now_ts()
    out_dir = os.path.join(out_root, f"{cfg['task']}_{run_id}_s{seed}")
    ensure_dir(out_dir)
    snapshot_run_info(out_dir, {"task": cfg["task"]})
    with open(os.path.join(out_dir, "config.resolved.yaml"), "w", encoding="utf-8") as f:
        import yaml as _yaml
        _yaml.safe_dump(cfg, f, sort_keys=False)

    metric_names, abs_thr, delta_thr = resolve_thresholds(cfg)
    budgets_cfg = cfg.get("budgets", {})
    delta_tau = float(budgets_cfg["delta_tau_hours"])
    plan = plan_time_budget(delta_tau, cfg.get("steps"), budgets_cfg)

    registry = BuildRegistry(cfg.get("build_registry_path", "artifacts/registry/build_states.json"))
    prev_state = registry.latest(cfg["task"], promoted_only=True)
    prev_metrics = prev_state.metrics if prev_state else {}
    producer_info = dict(cfg.get("producer", {}))
    producer_info.setdefault("pipeline", "experiments.run_experiment")
    producer_info.update({"run_id": run_id, "seed": seed})
    system_info = {
        "model": cfg.get("model", {}),
        "train": cfg.get("train", {}),
        "scope": cfg.get("scope", {}),
    }
    dataset_info = {}
    tau_label = float(plan.budgets.get("label", 0.0))
    tau_train = float(plan.budgets.get("train", 0.0))
    tau_eval = float(plan.budgets.get("eval", 0.0))

    if cfg["task"] == "tabular":
        data_cfg = cfg["data"]
        X_train, X_val, y_train, y_val = load_tabular(
            name=data_cfg.get("name", "adult"),
            test_size=data_cfg.get("test_size", 0.2),
            random_state=data_cfg.get("random_state", 42),
            fetch_from_openml=bool(data_cfg.get("fetch_from_openml", True)),
            use_local_csv=bool(data_cfg.get("use_local_csv", False)),
            local_csv_path=data_cfg.get("local_csv_path", ""),
            local_target_column=data_cfg.get("local_target_column", ""),
        )
        dataset_info = {
            "name": data_cfg.get("name", "adult"),
            "train_rows": int(X_train.shape[0]),
            "val_rows": int(X_val.shape[0]),
            "random_state": data_cfg.get("random_state", 42),
            "local_csv_path": data_cfg.get("local_csv_path"),
            "use_local_csv": bool(data_cfg.get("use_local_csv", False)),
        }
        calib = ScopeCalib(labels_per_hour=cfg["scope"].get("labels_per_hour", 5000),
                           iters_per_second=cfg["scope"].get("iters_per_second", 20),
                           eval_rows_per_second=cfg["scope"].get("eval_rows_per_second", 5000))
        assert (tau_label + tau_train + tau_eval) <= (delta_tau + 1e-9), "Budget split exceeds Δτ"

        cap_labels = label_capacity(tau_label, calib)
        n_train = min(cap_labels, X_train.shape[0])
        X_train_l, y_train_l = X_train[:n_train], y_train[:n_train]

        iters = train_iterations(tau_train * 3600.0, calib)
        model = build_tabular_model(cfg["model"]["kind"], cfg["model"].get("params", {}))
        model = fit_tabular_with_budget(model, X_train_l, y_train_l, iters=iters)

        eval_rows = max(1, eval_capacity(tau_eval * 3600.0, calib, vision=False))
        idx = np.arange(len(y_val))
        np.random.default_rng(seed).shuffle(idx)
        idx_sub = idx[:min(eval_rows, len(idx))]
        y_val_sub = y_val[idx_sub]
        y_pred_sub = model.predict(X_val[idx_sub])
        metrics_sub = compute_metrics(y_val_sub, y_pred_sub, metric_names)

        y_pred_full = model.predict(X_val)
        metrics_full = compute_metrics(y_val, y_pred_full, metric_names)

        decisions = []
        for frac in [0.3, 0.6, 1.0]:
            k = max(1, int(frac * len(y_val)))
            y_slice = y_val[:k]
            y_pred_slice = y_pred_full[:k]
            m_slice = compute_metrics(y_slice, y_pred_slice, metric_names)
            decisions.append(absolute_gate(m_slice, abs_thr))
        M = metric_availability(decisions)

        result = {
            "task": "tabular",
            "seed": seed,
            "budgets": {"tau_label_h": tau_label, "tau_train_h": tau_train, "tau_eval_h": tau_eval, "delta_tau_h": delta_tau},
            "metrics_sub": metrics_sub,
            "metrics_full": metrics_full,
            "metric_availability": int(M),
            "n_train_labeled": int(n_train),
            "iters": int(iters),
            "eval_rows": int(len(y_val_sub)),
        }

    elif cfg["task"] == "vision":
        calib = ScopeCalib(eval_rows_per_second=0,
                           eval_samples_per_sec=cfg["scope"].get("eval_samples_per_sec", 400),
                           labels_per_hour=cfg["scope"].get("labels_per_hour", 200))
        tau_label = float(cfg["budgets"]["tau_label_hours"])
        tau_train = float(cfg["budgets"]["tau_train_hours"])
        tau_eval  = float(cfg["budgets"]["tau_eval_hours"])
        delta_tau = float(cfg["budgets"]["delta_tau_hours"])
        assert (tau_label + tau_train + tau_eval) <= (delta_tau + 1e-9), "Budget split exceeds Δτ"

        train_loader, val_loader, num_classes = load_vision_data(
            data_root=cfg["data"]["data_root"],
            img_size=int(cfg["data"]["img_size"]),
            batch_size=int(cfg["train"]["batch_size"]),
            num_workers=int(cfg["train"]["num_workers"]),
        )
        dataset_info = {
            "data_root": cfg["data"]["data_root"],
            "img_size": int(cfg["data"]["img_size"]),
            "train_samples": int(len(train_loader.dataset)),
            "val_samples": int(len(val_loader.dataset)),
        }

        model = build_resnet(num_classes=num_classes, model_name=cfg["train"].get("model", "resnet18"))
        max_seconds = float(cfg["scope"].get("train_max_seconds", tau_train * 3600.0))
        model, epochs_done = train_with_time_budget(
            model, train_loader,
            lr=float(cfg["train"]["lr"]),
            weight_decay=float(cfg["train"]["weight_decay"]),
            max_epochs=int(cfg["train"]["max_epochs"]),
            max_seconds=max_seconds,
            device="cpu",
        )
        y_true_full, y_pred_full = predict_logits(model, val_loader, device="cpu")

        eval_samples = max(1, eval_capacity(tau_eval * 3600.0, calib, vision=True))
        k = min(eval_samples, len(y_true_full))
        y_true_sub = y_true_full[:k]
        y_pred_sub = y_pred_full[:k]

        metrics_sub = compute_metrics(y_true_sub, y_pred_sub, metric_names)
        metrics_full = compute_metrics(y_true_full, y_pred_full, metric_names)

        decisions = []
        N = len(y_true_full)
        for frac in [0.3, 0.6, 1.0]:
            k2 = max(1, int(frac * N))
            decisions.append(absolute_gate(compute_metrics(y_true_full[:k2], y_pred_full[:k2], metric_names), abs_thr))
        M = metric_availability(decisions)

        result = {
            "task": "vision",
            "seed": seed,
            "budgets": {"tau_label_h": tau_label, "tau_train_h": tau_train, "tau_eval_h": tau_eval, "delta_tau_h": delta_tau},
            "metrics_sub": metrics_sub,
            "metrics_full": metrics_full,
            "metric_availability": int(M),
            "epochs_done": int(epochs_done),
            "eval_samples": int(k),
            "num_classes": int(num_classes),
        }
    else:
        raise ValueError(f"Unknown task: {cfg['task']}")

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
    result.update({
        "abs_accept_sub": bool(abs_accept_sub),
        "abs_accept_full": bool(abs_accept_full),
        "delta_accept_full": bool(delta_accept_full),
        "promote": promote,
        "plan": plan_info,
        "prev_metrics": prev_metrics,
    })

    time_window_info = {
        "delta_tau_h": delta_tau,
        "tau_label_h": tau_label,
        "tau_train_h": tau_train,
        "tau_eval_h": tau_eval,
        "plan_cost_h": plan.total_cost,
        "plan_feasible": plan.feasible,
        "selected_required": plan.selected_required,
        "selected_optional": plan.selected_optional,
    }
    build_state = BuildState(
        task=cfg["task"],
        build_id=os.path.basename(out_dir),
        producer=producer_info,
        system=system_info,
        datasets=dataset_info,
        time_window=time_window_info,
        metrics=result["metrics_full"],
        prev_metrics=prev_metrics,
        promoted=promote,
    )
    registry.record(build_state)

    csv_path = os.path.join(out_dir, "metrics.csv")
    keys = sorted(result.keys())
    flat = {}
    for k in keys:
        v = result[k]
        if isinstance(v, dict):
            for kk, vv in v.items():
                flat[f"{k}.{kk}"] = vv
        else:
            flat[k] = v
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = __import__("csv").writer(f)
        w.writerow(list(flat.keys()))
        w.writerow([flat[k] for k in flat.keys()])
    save_json(result, os.path.join(out_dir, "metrics.json"))
    print(f"[OK] Wrote results to: {out_dir}")
    return result

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Path to YAML config")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = __import__("yaml").safe_load(f)
    run(cfg, seed=args.seed)

if __name__ == "__main__":
    main()
