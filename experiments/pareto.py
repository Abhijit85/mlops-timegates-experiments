
import argparse, os, json, csv, glob

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", default="artifacts/runs")
    ap.add_argument("--out_csv", default="artifacts/pareto.csv")
    args = ap.parse_args()

    rows = []
    for run_dir in glob.glob(os.path.join(args.runs_dir, "*")):
        jpath = os.path.join(run_dir, "metrics.json")
        if not os.path.isfile(jpath):
            continue
        with open(jpath, "r", encoding="utf-8") as f:
            j = json.load(f)
        metrics = j.get("metrics_full", {})
        quality = None
        for k in ["f1_macro", "f1_binary", "accuracy"]:
            if k in metrics:
                quality = float(metrics[k])
                break
        budgets = j.get("budgets", {})
        cost = float(budgets.get("tau_label_h", 0.0) + budgets.get("tau_train_h", 0.0) + budgets.get("tau_eval_h", 0.0))
        rows.append({"run_dir": run_dir, "quality": quality, "cost_h": cost})

    rows = [r for r in rows if r["quality"] is not None]
    rows_sorted = sorted(rows, key=lambda r: (-r["quality"], r["cost_h"]))
    pareto = []
    min_cost = float("inf")
    best_quality = -1.0
    for r in rows_sorted:
        if (r["quality"] > best_quality) or (r["cost_h"] < min_cost - 1e-12):
            pareto.append(r)
            if r["quality"] > best_quality:
                best_quality = r["quality"]
            if r["cost_h"] < min_cost:
                min_cost = r["cost_h"]

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["run_dir", "quality", "cost_h"])
        w.writeheader()
        for r in pareto:
            w.writerow(r)
    print(f"[OK] Wrote Pareto set to: {args.out_csv} ({len(pareto)} points)")

if __name__ == "__main__":
    main()
