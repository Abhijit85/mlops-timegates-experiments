
import argparse, os, yaml, itertools, subprocess, sys, time, copy

def combos(vals):
    keys = ["tau_label_hours", "tau_train_hours", "tau_eval_hours"]
    for v in itertools.product(*[vals[k] for k in keys]):
        yield dict(zip(keys, v))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    sweep = cfg["sweep"]
    grid = {
        "tau_label_hours": sweep["tau_label_hours"],
        "tau_train_hours": sweep["tau_train_hours"],
        "tau_eval_hours":  sweep["tau_eval_hours"],
    }
    delta_tau = float(sweep["delta_tau_hours"])
    slice_sets = sweep.get("metric_slices")
    if slice_sets:
        slice_sets = [list(s) for s in slice_sets]
    else:
        slice_sets = [cfg.get("metric_slices", [0.3, 0.6, 1.0])]

    session_dir = os.environ.get("RUNS_SESSION_DIR")
    if not session_dir:
        session_dir = f"sweep_{time.strftime('%Y%m%d-%H%M%S')}"
    print(f"[info] Sweep outputs will be stored under session folder: {session_dir}")

    runs = 0
    for c in combos(grid):
        if sweep.get("constraint", "none") == "sum_leq_delta_tau":
            if (c["tau_label_hours"] + c["tau_train_hours"] + c["tau_eval_hours"]) > delta_tau + 1e-9:
                continue
        for slice_idx, slice_set in enumerate(slice_sets):
            cfg2 = copy.deepcopy(cfg)
            cfg2["budgets"] = {
                "delta_tau_hours": delta_tau,
                **c
            }
            cfg2["metric_slices"] = slice_set
            conf_path = f".tmp_config_{time.time_ns()}.yaml"
            with open(conf_path, "w", encoding="utf-8") as f:
                yaml.safe_dump(cfg2, f, sort_keys=False)
            for s in range(args.seeds):
                cmd = [sys.executable, "-m", "experiments.run_experiment", "--config", conf_path, "--seed", str(7+s)]
                print(f"Running slices[{slice_idx}] seed {7+s}:", " ".join(cmd))
                env = os.environ.copy()
                env["RUNS_SESSION_DIR"] = session_dir
                subprocess.run(cmd, check=True, env=env)
            os.remove(conf_path)
            runs += 1
    print(f"Completed {runs} slice sets per grid point (x {args.seeds} seeds)")

if __name__ == "__main__":
    main()
