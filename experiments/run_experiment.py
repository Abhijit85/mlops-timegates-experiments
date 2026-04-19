import argparse, os, sys, yaml, csv, numpy as np, warnings
from pathlib import Path
from torch.utils.data import DataLoader, Subset

# Make module execution work without requiring PYTHONPATH=src.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from core.utils import set_all_seeds, ensure_dir, save_json, now_ts, snapshot_run_info
from core.metrics import compute_metrics
from core.gates import absolute_gate, metric_availability, gate_abs_timebounded, gate_rel_timebounded
from core.scope import ScopeCalib, train_iterations, eval_capacity
from core.datasets import load_tabular, load_vision_data, apply_tabular_noise, NoisyLabelDataset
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

def resolve_noise_cfg(noise_cfg, split: str):
    if not isinstance(noise_cfg, dict):
        return {}
    merged = {k: v for k, v in noise_cfg.items() if k not in ("train", "val")}
    split_cfg = noise_cfg.get(split, {}) if isinstance(noise_cfg.get(split, {}), dict) else {}
    merged.update(split_cfg)
    suffix = f"_{split}"
    for k, v in noise_cfg.items():
        if isinstance(k, str) and k.endswith(suffix):
            merged[k[: -len(suffix)]] = v
    return merged

def simulate_label_availability(tau_label_h: float, base_labels_per_hour: float, cfg: dict,
                                rng: np.random.Generator):
    cfg = cfg or {}
    rate_mean = float(cfg.get("annotator_rate_multiplier_mean", 1.0))
    rate_std = float(cfg.get("annotator_rate_multiplier_std", 0.0))
    rate_mult = float(rng.normal(rate_mean, rate_std)) if rate_std > 0 else rate_mean
    rate_mult = max(0.0, rate_mult)
    labels_per_hour_eff = base_labels_per_hour * rate_mult
    attempted = int(max(0.0, tau_label_h) * labels_per_hour_eff + 1e-9)

    lat_mean = float(cfg.get("latency_mean_hours", 0.0))
    lat_std = float(cfg.get("latency_std_hours", 0.0))
    if attempted == 0:
        available = 0
        lat_samples = np.array([], dtype=float)
    elif lat_mean <= 0.0 and lat_std <= 0.0:
        available = attempted
        lat_samples = np.zeros(attempted, dtype=float)
    else:
        dist = str(cfg.get("latency_distribution", "normal")).lower()
        if dist == "lognormal":
            # Interpret mean/std as lognormal parameters in hours.
            lat_samples = rng.lognormal(mean=lat_mean, sigma=lat_std, size=attempted)
        else:
            lat_samples = rng.normal(loc=lat_mean, scale=lat_std, size=attempted)
            lat_samples = np.clip(lat_samples, 0.0, None)
        if tau_label_h <= 0.0:
            available = 0
        else:
            label_times = rng.uniform(0.0, tau_label_h, size=attempted)
            available = int(np.sum(label_times + lat_samples <= tau_label_h))

    stats = {
        "annotator_rate_multiplier": rate_mult,
        "labels_per_hour_effective": labels_per_hour_eff,
        "labels_attempted": int(attempted),
        "labels_available": int(available),
        "latency_distribution": str(cfg.get("latency_distribution", "normal")),
        "latency_mean_hours": lat_mean,
        "latency_std_hours": lat_std,
    }
    if lat_samples.size:
        stats["latency_mean_observed_h"] = float(np.mean(lat_samples))
        stats["latency_p95_h"] = float(np.quantile(lat_samples, 0.95))
    return attempted, available, stats

def run(cfg, seed=7):
    set_all_seeds(seed)
    out_root = cfg.get("output_dir", "artifacts/runs")
    run_id = now_ts()
    session_dir = os.environ.get("RUNS_SESSION_DIR", f"session_{run_id}")
    session_root = os.path.join(out_root, session_dir)
    ensure_dir(session_root)
    out_dir = os.path.join(session_root, f"{cfg['task']}_{run_id}_s{seed}")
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

    metric_slices_used = cfg.get("metric_slices")
    if cfg["task"] == "tabular":
        data_cfg = cfg["data"]
        noise_cfg = data_cfg.get("noise", {}) or {}
        labeling_cfg = data_cfg.get("labeling_sim", {}) or {}
        X_train, X_val, y_train, y_val = load_tabular(
            name=data_cfg.get("name", "adult"),
            test_size=data_cfg.get("test_size", 0.2),
            random_state=data_cfg.get("random_state", 42),
            fetch_from_openml=bool(data_cfg.get("fetch_from_openml", True)),
            use_local_csv=bool(data_cfg.get("use_local_csv", False)),
            local_csv_path=data_cfg.get("local_csv_path", ""),
            local_target_column=data_cfg.get("local_target_column", ""),
        )
        num_classes = int(np.unique(y_train).size)
        rng_train = np.random.default_rng(seed)
        rng_val = np.random.default_rng(seed + 1)
        train_noise_cfg = resolve_noise_cfg(noise_cfg, "train")
        val_noise_cfg = resolve_noise_cfg(noise_cfg, "val")
        X_train, y_train, train_noise_stats = apply_tabular_noise(
            X_train, y_train, train_noise_cfg, rng_train, num_classes
        )
        X_val, y_val, val_noise_stats = apply_tabular_noise(
            X_val, y_val, val_noise_cfg, rng_val, num_classes
        )
        dataset_info = {
            "name": data_cfg.get("name", "adult"),
            "train_rows": int(X_train.shape[0]),
            "val_rows": int(X_val.shape[0]),
            "random_state": data_cfg.get("random_state", 42),
            "local_csv_path": data_cfg.get("local_csv_path"),
            "use_local_csv": bool(data_cfg.get("use_local_csv", False)),
            "noise": {
                "config": noise_cfg,
                "train": train_noise_stats,
                "val": val_noise_stats,
            },
            "labeling_sim": labeling_cfg,
        }
        calib = ScopeCalib(labels_per_hour=cfg["scope"].get("labels_per_hour", 5000),
                           iters_per_second=cfg["scope"].get("iters_per_second", 20),
                           eval_rows_per_second=cfg["scope"].get("eval_rows_per_second", 5000))
        assert (tau_label + tau_train + tau_eval) <= (delta_tau + 1e-9), "Budget split exceeds Δτ"

        _, cap_labels, label_stats = simulate_label_availability(
            tau_label, calib.labels_per_hour, labeling_cfg, np.random.default_rng(seed + 2)
        )
        n_train = min(cap_labels, X_train.shape[0])
        X_train_l, y_train_l = X_train[:n_train], y_train[:n_train]

        unique_subset = np.unique(y_train_l)
        can_train = n_train >= 2 and unique_subset.size >= 2

        if can_train:
            iters = train_iterations(tau_train * 3600.0, calib)
            model = build_tabular_model(cfg["model"]["kind"], cfg["model"].get("params", {}))
            model = fit_tabular_with_budget(model, X_train_l, y_train_l, iters=iters)
        else:
            warnings.warn("Not enough labeled samples or class diversity for training; using a majority-class predictor.")
            class MajorityPredictor:
                def __init__(self, majority_label: int):
                    self.majority_label = majority_label
                def predict(self, X):
                    return np.full(shape=(len(X),), fill_value=self.majority_label, dtype=int)
            # derive majority from the full (unrestricted) training pool so we still honor dataset priors
            all_vals, counts = np.unique(y_train, return_counts=True)
            majority_label = int(all_vals[np.argmax(counts)])
            model = MajorityPredictor(majority_label)
            iters = 0

        eval_rows = max(1, eval_capacity(tau_eval * 3600.0, calib, vision=False))
        idx = np.arange(len(y_val))
        np.random.default_rng(seed).shuffle(idx)
        idx_sub = idx[:min(eval_rows, len(idx))]
        y_val_sub = y_val[idx_sub]
        y_pred_sub = model.predict(X_val[idx_sub])
        metrics_sub = compute_metrics(y_val_sub, y_pred_sub, metric_names)

        y_pred_full = model.predict(X_val)
        metrics_full = compute_metrics(y_val, y_pred_full, metric_names)

        metric_slices = metric_slices_used or [0.05, 0.2, 0.5, 1.0]
        metric_slices = sorted({min(1.0, max(0.0, float(frac))) for frac in metric_slices})
        metric_slices_used = metric_slices
        decisions = []
        for frac in metric_slices:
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
            "labeling_sim": label_stats,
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

        data_cfg = cfg["data"]
        noise_cfg = data_cfg.get("noise", {}) or {}
        labeling_cfg = data_cfg.get("labeling_sim", {}) or {}
        train_ds, val_ds, num_classes = load_vision_data(
            data_root=cfg["data"]["data_root"],
            img_size=int(cfg["data"]["img_size"]),
            batch_size=int(cfg["train"]["batch_size"]),
            num_workers=int(cfg["train"]["num_workers"]),
            return_datasets=True,
        )
        train_noise_cfg = resolve_noise_cfg(noise_cfg, "train")
        val_noise_cfg = resolve_noise_cfg(noise_cfg, "val")
        rng_train = np.random.default_rng(seed)
        rng_val = np.random.default_rng(seed + 1)
        if (train_noise_cfg or val_noise_cfg) and NoisyLabelDataset is None:
            raise RuntimeError("Noise injection for vision requires torch/torchvision.")
        train_noise_stats = dict(train_noise_cfg) if train_noise_cfg else {}
        val_noise_stats = dict(val_noise_cfg) if val_noise_cfg else {}
        if train_noise_cfg:
            train_ds = NoisyLabelDataset(
                train_ds,
                num_classes=num_classes,
                label_flip_prob=float(train_noise_cfg.get("label_flip_prob", 0.0)),
                image_noise_std=float(train_noise_cfg.get("image_noise_std", 0.0)),
                rng=rng_train,
            )
            train_noise_stats["label_flip_frac"] = float(train_ds.label_flip_frac)
        if val_noise_cfg:
            val_ds = NoisyLabelDataset(
                val_ds,
                num_classes=num_classes,
                label_flip_prob=float(val_noise_cfg.get("label_flip_prob", 0.0)),
                image_noise_std=float(val_noise_cfg.get("image_noise_std", 0.0)),
                rng=rng_val,
            )
            val_noise_stats["label_flip_frac"] = float(val_ds.label_flip_frac)
        dataset_info = {
            "data_root": cfg["data"]["data_root"],
            "img_size": int(cfg["data"]["img_size"]),
            "train_samples_total": int(len(train_ds)),
            "val_samples": int(len(val_ds)),
            "noise": {
                "config": noise_cfg,
                "train": train_noise_stats,
                "val": val_noise_stats,
            },
            "labeling_sim": labeling_cfg,
        }

        rng = np.random.default_rng(seed)
        total_train = len(train_ds)
        _, cap_labels, label_stats = simulate_label_availability(
            tau_label, calib.labels_per_hour, labeling_cfg, np.random.default_rng(seed + 2)
        )
        labeled_count = max(1, min(int(cap_labels), total_train))
        indices = np.arange(total_train)
        rng.shuffle(indices)
        labeled_idx = np.sort(indices[:labeled_count])
        train_subset = Subset(train_ds, labeled_idx.tolist())
        batch_size = int(cfg["train"]["batch_size"])
        num_workers = int(cfg["train"]["num_workers"])
        train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        dataset_info["labeled_samples"] = int(labeled_count)
        dataset_info["label_fraction"] = float(labeled_count / total_train if total_train else 0.0)

        model = build_resnet(
            num_classes=num_classes,
            model_name=cfg["train"].get("model", "resnet18"),
            pretrained=bool(cfg["train"].get("pretrained", False)),
        )
        train_seconds_budget = max(0.0, tau_train * 3600.0)
        scope_limit = float(cfg["scope"].get("train_max_seconds", train_seconds_budget if train_seconds_budget > 0 else 0.0))
        if train_seconds_budget > 0 and scope_limit > 0:
            max_seconds = min(scope_limit, train_seconds_budget)
        elif train_seconds_budget > 0:
            max_seconds = train_seconds_budget
        else:
            max_seconds = scope_limit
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

        metric_slices_used = cfg.get("metric_slices", [0.05, 0.2, 0.5, 1.0]) or [1.0]
        decisions = []
        N = len(y_true_full)
        for frac in metric_slices_used:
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
            "n_train_labeled": int(labeled_count),
            "labeling_sim": label_stats,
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
        "session_dir": session_dir,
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
    write_run_log(out_dir, cfg["task"], seed, session_dir, result, dataset_info, metric_slices_used)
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

def write_run_log(out_dir, task, seed, session_dir, result, dataset_info, metric_slices):
    log_dir = os.path.join(out_dir, "logs")
    ensure_dir(log_dir)
    log_path = os.path.join(log_dir, "run.log")
    budgets = result.get("budgets", {})
    lines = [
        f"session: {session_dir}",
        f"task: {task}",
        f"seed: {seed}",
        f"budgets: Δτ={budgets.get('delta_tau_h')}h label={budgets.get('tau_label_h')}h "
        f"train={budgets.get('tau_train_h')}h eval={budgets.get('tau_eval_h')}h",
        f"labeling_sim: {result.get('labeling_sim')}",
        f"metric_slices: {metric_slices}",
        f"metric_availability: {result.get('metric_availability')}",
        f"abs_accept_full: {result.get('abs_accept_full')}",
        f"abs_accept_sub: {result.get('abs_accept_sub')}",
        f"delta_accept_full: {result.get('delta_accept_full')}",
        f"promote: {result.get('promote')}",
        f"metrics_full: {result.get('metrics_full')}",
        f"metrics_sub: {result.get('metrics_sub')}",
        f"dataset_info: {dataset_info}",
    ]
    with open(log_path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(str(line) + "\n")

if __name__ == "__main__":
    main()
