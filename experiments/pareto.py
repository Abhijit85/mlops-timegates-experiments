
import argparse, os, json, csv, glob

try:
    import matplotlib.pyplot as plt
    HAS_MPL = True
except Exception:
    HAS_MPL = False

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", default="artifacts/runs")
    ap.add_argument("--out_csv", default="artifacts/pareto.csv")
    ap.add_argument("--out_plot", default="artifacts/pareto.png")
    args = ap.parse_args()

    rows = []
    metric_files = glob.glob(os.path.join(args.runs_dir, "**", "metrics.json"), recursive=True)
    for jpath in metric_files:
        run_dir = os.path.dirname(jpath)
        with open(jpath, "r", encoding="utf-8") as f:
            j = json.load(f)
        metrics = j.get("metrics_full", {})
        quality = None
        for k in ["f1_macro", "f1_binary", "accuracy"]:
            if k in metrics:
                quality = float(metrics[k])
                break
        budgets = j.get("budgets", {})
        tau_label = float(budgets.get("tau_label_h", 0.0))
        tau_train = float(budgets.get("tau_train_h", 0.0))
        tau_eval = float(budgets.get("tau_eval_h", 0.0))
        cost = tau_label + tau_train + tau_eval
        rows.append({
            "run_dir": run_dir,
            "quality": quality,
            "cost_h": cost,
            "tau_label_h": tau_label,
            "tau_train_h": tau_train,
            "tau_eval_h": tau_eval,
        })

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
        fieldnames = ["run_dir", "quality", "cost_h", "tau_label_h", "tau_train_h", "tau_eval_h"]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in pareto:
            w.writerow(r)
    print(f"[OK] Wrote Pareto set to: {args.out_csv} ({len(pareto)} points)")

    if not HAS_MPL:
        print("[WARN] matplotlib not available; skipping Pareto plot.")
        return

    if not rows:
        print("[WARN] No runs available to plot.")
        return

    os.makedirs(os.path.dirname(args.out_plot), exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    pareto_dirs = {r["run_dir"] for r in pareto}
    dominated = [r for r in rows if r["run_dir"] not in pareto_dirs]

    if dominated:
        ax.scatter([r["cost_h"] for r in dominated], [r["quality"] for r in dominated],
                   color="#1f77b4", alpha=0.8, label="Total runs")
    if pareto:
        ax.scatter([r["cost_h"] for r in pareto], [r["quality"] for r in pareto],
                   color="#2ca02c", edgecolors="#ffffbf", linewidths=1.0,
                   s=50, label="Pareto runs", zorder=3)
        pareto_sorted = sorted(pareto, key=lambda r: r["cost_h"])
        ax.plot([r["cost_h"] for r in pareto_sorted],
                [r["quality"] for r in pareto_sorted],
                linestyle="--", color="#2ca02c", linewidth=1.2, label="Pareto frontier")
        for r in pareto_sorted:
            ax.annotate(os.path.basename(r["run_dir"]),
                        (r["cost_h"], r["quality"]),
                        textcoords="offset points", xytext=(3, 3), fontsize=6)
    ax.set_xlabel("Total budget (hours)")
    ax.set_ylabel("Quality")
    ax.set_title("Pareto frontier: quality vs Δτ cost")
    ax.legend()
    legend_blurb = "\n".join([
        "Blue = Total runs",
        "Green dots = Pareto runs",
        "Green dashed = Pareto frontier",
    ])
    ax.text(0.02, 0.98, legend_blurb, transform=ax.transAxes,
            fontsize=8, va="top",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", alpha=0.7))
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(args.out_plot, dpi=200)
    plt.close(fig)
    print(f"[OK] Saved Pareto plot to: {args.out_plot}")

if __name__ == "__main__":
    main()
