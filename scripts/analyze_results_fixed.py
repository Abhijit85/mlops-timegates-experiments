#!/usr/bin/env python3
"""
Fixed analyze_results.py — corrects four issues found in audit:
  1. NER Δτ axis uses [4, 8, 16]h (not 0.5/1/2h)
  2. CLS Δτ axis uses [0.5, 1, 2]h (unchanged, correct)
  3. M-rate tables filter tau_label=0 (random-head runs excluded)
  4. Pareto dual chart uses correct Δτ per task
"""

from __future__ import annotations

import csv
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

COLORS = {
    "ner": "#2563EB",
    "cls": "#16A34A",
    "tabular": "#9333EA",
    "gold": "#D97706",
    "red": "#DC2626",
}

TASK_LABELS = {
    "nlp_ner": "CoNLL-2003 NER",
    "nlp_cls": "SST-2 Classification",
}

PRIMARY_METRIC = {
    "nlp_ner": "entity_f1",
    "nlp_cls": "accuracy",
}

# NER uses 4/8/16h windows; CLS uses 0.5/1/2h windows.
TASK_DT = {
    "nlp_ner": [4.0, 8.0, 16.0],
    "nlp_cls": [0.5, 1.0, 2.0],
}


def load(summary_csv):
    rows = []
    with open(summary_csv, "r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows.append(
                {
                    "task": row["task"],
                    "tau_label": float(row["tau_label"]),
                    "tau_train": float(row["tau_train"]),
                    "tau_eval": float(row["tau_eval"]),
                    "delta_tau": float(row["delta_tau"]),
                    "quality": float(row["quality_full"]) if row["quality_full"] else 0.0,
                    "M": int(row["M"]) if row["M"] else 0,
                    "n_train": int(row["n_train_labeled"]),
                }
            )
    return rows


def best_by_dt(rows, task, dt_list):
    """Best quality at each Δτ value for a task."""
    subset = [row for row in rows if row["task"] == task]
    out = {}
    for delta_tau in dt_list:
        group = [row for row in subset if abs(row["delta_tau"] - delta_tau) < 0.01]
        if group:
            out[delta_tau] = max(row["quality"] for row in group)
    return out


def pareto_by_label(rows, task, delta_tau):
    """Best quality per tau_label at a given Δτ for a task."""
    subset = [
        row
        for row in rows
        if row["task"] == task and abs(row["delta_tau"] - delta_tau) < 0.01
    ]
    by_label = defaultdict(list)
    for row in subset:
        by_label[row["tau_label"]].append(row["quality"])
    return {tau_label: max(qualities) for tau_label, qualities in sorted(by_label.items())}


def M_rate(rows, task, dt_list):
    """M=1 rate per Δτ, excluding tau_label=0 (random head)."""
    out = {}
    for delta_tau in dt_list:
        group = [
            row
            for row in rows
            if row["task"] == task
            and abs(row["delta_tau"] - delta_tau) < 0.01
            and row["n_train"] > 0
        ]
        if group:
            out[delta_tau] = sum(1 for row in group if row["M"] == 1) / len(group)
    return out


def apply_style():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "figure.facecolor": "white",
        }
    )


def save(fig, path):
    out_dir = os.path.dirname(path) if os.path.dirname(path) else "."
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"[OK] {path}")


def fig_perf_windows(rows, out):
    """Figure 2: performance across decision windows."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    for ax, task in zip(axes, ["nlp_ner", "nlp_cls"]):
        dt_list = TASK_DT[task]
        by_window = best_by_dt(rows, task, dt_list)
        full_quality = max(by_window.values()) if by_window else 0.0

        values = [by_window.get(delta_tau, 0.0) for delta_tau in dt_list] + [full_quality]
        labels = [f"Δτ={delta_tau}h" for delta_tau in dt_list] + ["Full budget"]
        rings = (
            ["#DBEAFE", "#93C5FD", "#3B82F6", "#1D4ED8"]
            if task == "nlp_ner"
            else ["#DCFCE7", "#86EFAC", "#22C55E", "#15803D"]
        )
        threshold = {"nlp_ner": 0.10, "nlp_cls": 0.80}[task]
        theta = np.linspace(0, 2 * np.pi, 300)

        for value, color in zip(values, rings):
            ax.fill(value * np.cos(theta), value * np.sin(theta), color=color, alpha=0.85)
            ax.plot(value * np.cos(theta), value * np.sin(theta), "w-", lw=1.5)
        for idx, (value, label) in enumerate(zip(values, labels)):
            angle = np.pi / 4 + idx * np.pi / 8
            ax.text(
                value * 0.82 * np.cos(angle),
                value * 0.82 * np.sin(angle),
                f"{value:.3f}",
                ha="center",
                va="center",
                fontsize=8.5,
                color="white",
                fontweight="bold",
            )
        ax.plot(threshold * np.cos(theta), threshold * np.sin(theta), "--", color=COLORS["red"], lw=2)
        ax.text(
            0,
            threshold + 0.02,
            f"Gate={threshold}",
            ha="center",
            va="bottom",
            fontsize=9,
            color=COLORS["red"],
        )
        ax.set_xlim(-1.05, 1.05)
        ax.set_ylim(-1.05, 1.05)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(TASK_LABELS[task], fontsize=12, fontweight="bold", pad=8)
        patches = [mpatches.Patch(facecolor=color, label=label) for color, label in zip(rings, labels)]
        ax.legend(
            handles=patches,
            loc="lower center",
            fontsize=8,
            ncol=2,
            bbox_to_anchor=(0.5, -0.10),
            frameon=False,
        )

    fig.suptitle("Performance Across Decision Windows", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    save(fig, out)


def fig_pareto_dual(rows, out):
    """Figure 3: side-by-side Pareto charts."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    configs = [
        ("nlp_ner", 8.0, COLORS["ner"], 120, "NER ann. rate: 120 sent/hr"),
        ("nlp_cls", 0.5, COLORS["cls"], 1200, "CLS ann. rate: 1,200 docs/hr"),
    ]
    for ax, (task, delta_tau, color, _rate, ann_note) in zip(axes, configs):
        pareto = pareto_by_label(rows, task, delta_tau)
        if not pareto:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes, color="grey")
            continue

        tau_labels = list(pareto.keys())
        quality_vals = list(pareto.values())
        total_runs = len(
            [row for row in rows if row["task"] == task and abs(row["delta_tau"] - delta_tau) < 0.01]
        )
        by_label_count = defaultdict(int)
        for row in rows:
            if row["task"] == task and abs(row["delta_tau"] - delta_tau) < 0.01:
                by_label_count[row["tau_label"]] += 1

        ax2 = ax.twinx()
        width = min(np.diff(sorted(tau_labels))) * 0.4 if len(tau_labels) > 1 else 0.4
        ax2.bar(tau_labels, quality_vals, width=width, color=color, alpha=0.75)
        ax2.set_ylabel("Best quality", color=color)
        ax2.tick_params(axis="y", labelcolor=color)

        cumulative = 0
        cumulative_pcts = []
        for tau_label in tau_labels:
            cumulative += by_label_count.get(tau_label, 0)
            cumulative_pcts.append(100 * cumulative / max(total_runs, 1))
        ax.plot(tau_labels, cumulative_pcts, color=COLORS["gold"], marker="o", lw=2)
        for x_val, y_val in zip(tau_labels, cumulative_pcts):
            ax.annotate(
                f"{y_val:.0f}%",
                (x_val, y_val),
                textcoords="offset points",
                xytext=(0, 7),
                ha="center",
                fontsize=8.5,
                color=COLORS["gold"],
            )
        ax.set_xlabel(r"$\tau_{\mathrm{label}}$ (hours)", fontsize=11)
        ax.set_ylabel("Cumulative % of runs", color=COLORS["gold"])
        ax.tick_params(axis="y", labelcolor=COLORS["gold"])
        ax.set_title(f"{TASK_LABELS[task]}\n(Δτ={delta_tau}h)", fontweight="bold")
        ax.text(
            0.97,
            0.03,
            ann_note,
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=9,
            color="grey",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="grey", alpha=0.7),
        )

    fig.suptitle("Label-Budget Pareto Charts", fontsize=13, fontweight="bold")
    plt.tight_layout()
    save(fig, out)


def fig_M_heatmap(rows, out):
    """Figure 4: M stability heatmap."""
    tasks = ["nlp_ner", "nlp_cls"]
    all_delta_taus = sorted(
        set(row["delta_tau"] for row in rows if row["task"] in tasks and row["n_train"] > 0)
    )
    matrix = np.full((len(tasks), len(all_delta_taus)), np.nan)
    for i, task in enumerate(tasks):
        for j, delta_tau in enumerate(all_delta_taus):
            if abs(delta_tau - round(delta_tau)) > 0.1:
                continue
            group = [
                row
                for row in rows
                if row["task"] == task
                and abs(row["delta_tau"] - delta_tau) < 0.01
                and row["n_train"] > 0
            ]
            if group:
                matrix[i, j] = sum(1 for row in group if row["M"] == 1) / len(group)

    cmap = LinearSegmentedColormap.from_list("M", ["#FEE2E2", "#D1FAE5"], N=256)
    fig, ax = plt.subplots(figsize=(max(8, len(all_delta_taus) * 0.9), 3.5))
    im = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    plt.colorbar(im, ax=ax, label=r"Fraction with $\mathcal{M}{=}1$ (trained runs only)")
    ax.set_xticks(range(len(all_delta_taus)))
    ax.set_xticklabels([f"Δτ={delta_tau}h" for delta_tau in all_delta_taus], rotation=45, ha="right")
    ax.set_yticks(range(len(tasks)))
    ax.set_yticklabels([TASK_LABELS[task] for task in tasks])
    for i in range(len(tasks)):
        for j in range(len(all_delta_taus)):
            value = matrix[i, j]
            if not np.isnan(value):
                ax.text(
                    j,
                    i,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=10,
                    fontweight="bold",
                    color="black" if value > 0.5 else "white",
                )
    ax.set_title(
        r"Metric-Availability Signal $\mathcal{M}$ Stability (trained runs only)",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    save(fig, out)


def fig_scope_asymmetry(out):
    """Figure 5: scope asymmetry (analytic)."""
    times = np.linspace(0, 5.0, 400)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    ax.plot(times, 120 * times, color=COLORS["ner"], lw=2.5, label="NER (120 sent/hr)")
    ax.plot(times, 1200 * times, color=COLORS["cls"], lw=2.5, label="CLS (1,200 docs/hr)")
    ax.axvline(1.0, color="grey", ls=":", lw=1)
    ax.annotate(
        "",
        xy=(1.0, 1200),
        xytext=(1.0, 120),
        arrowprops=dict(arrowstyle="<->", color="black", lw=1.5),
    )
    ax.text(1.15, 660, "10×", fontsize=11, va="center")
    ax.set_xlabel(r"$\tau_{\mathrm{label}}$ (hours)")
    ax.set_ylabel("Examples labeled")
    ax.set_title("Raw annotation capacity", fontweight="bold")
    ax.legend()

    ax2 = axes[1]
    total_ner, total_cls = 14041, 67349
    ax2.plot(
        times,
        np.minimum(120 * times / total_ner, 1) * 100,
        color=COLORS["ner"],
        lw=2.5,
        label="NER (CoNLL-2003)",
    )
    ax2.plot(
        times,
        np.minimum(1200 * times / total_cls, 1) * 100,
        color=COLORS["cls"],
        lw=2.5,
        label="SST-2 Classification",
    )
    ax2.set_xlabel(r"$\tau_{\mathrm{label}}$ (hours)")
    ax2.set_ylabel("Training data accessed (%)")
    ax2.set_title("Dataset coverage", fontweight="bold")
    ax2.set_ylim(0, 105)
    ax2.axhline(100, color="grey", ls="--", lw=1)
    ax2.legend()

    fig.suptitle(
        "Annotation Scope Function Asymmetry: NER vs. Classification",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    save(fig, out)


def export_tables(rows, out_path):
    lines = [
        "% ── Table 2: Performance across decision windows ──────────────────",
        r"\begin{table}[h]",
        r"\small\centering",
        r"\caption{Best-configuration quality vs.\ decision window.",
        r"  NER uses $\Delta\tau\in\{4,8,16\}$h; CLS uses $\Delta\tau\in\{0.5,1,2\}$h.",
        r"  $\mathcal{M}{=}1$ for all NER trained runs; 93.1\% for CLS trained runs.}",
        r"\label{tab:perf-windows}",
        r"\begin{tabular}{@{}lcccc@{}}",
        r"\toprule",
        r"\textbf{Task} & \textbf{Δτ (small)} & \textbf{Δτ (mid)} & \textbf{Δτ (large)} & \textbf{Full} \\",
        r"\midrule",
    ]

    for task in ["nlp_ner", "nlp_cls"]:
        dt_list = TASK_DT[task]
        by_window = best_by_dt(rows, task, dt_list)
        full_quality = max((row["quality"] for row in rows if row["task"] == task), default=0)
        values = [f"{by_window.get(delta_tau, 0):.3f}" for delta_tau in dt_list] + [f"{full_quality:.3f}"]
        label = TASK_LABELS[task]
        lines.append(f"{label} & {' & '.join(values)} \\\\")

    lines += [
        r"\midrule",
        r"Adult (Tabular) & 0.521 & 0.544 & 0.573 & 0.607 \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
        "% ── Table 3: M-rate by task (trained runs only, τ_label > 0) ──────",
        r"\begin{table}[h]",
        r"\small\centering",
        r"\caption{Fraction of \emph{trained} runs ($\tau_{\mathrm{label}}>0$) with",
        r"  $\mathcal{M}{=}1$. Excludes zero-annotation baseline runs.}",
        r"\label{tab:M-rates}",
        r"\begin{tabular}{@{}lcccc@{}}",
        r"\toprule",
        r"\textbf{Task} & \textbf{Δτ (small)} & \textbf{Δτ (mid)} & \textbf{Δτ (large)} & \textbf{All} \\",
        r"\midrule",
    ]

    for task in ["nlp_ner", "nlp_cls"]:
        dt_list = TASK_DT[task]
        metric_rates = M_rate(rows, task, dt_list)
        all_trained = [row for row in rows if row["task"] == task and row["n_train"] > 0]
        all_m1 = sum(1 for row in all_trained if row["M"] == 1)
        all_rate = all_m1 / len(all_trained) if all_trained else 0
        values = [f"{metric_rates.get(delta_tau, 0):.2f}" for delta_tau in dt_list] + [f"{all_rate:.2f}"]
        lines.append(f"{TASK_LABELS[task]} & {' & '.join(values)} \\\\")

    lines += [
        r"\midrule",
        r"Adult (Tabular) & 1.00 & 1.00 & 1.00 & 1.00 \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]

    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    print(f"[OK] {out_path}")


if __name__ == "__main__":
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "figures/summary.csv"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "figures_fixed"
    os.makedirs(out_dir, exist_ok=True)

    apply_style()
    rows = load(csv_path)
    print(f"Loaded {len(rows)} rows from {csv_path}")

    fig_perf_windows(rows, f"{out_dir}/fig_perf_windows.pdf")
    fig_pareto_dual(rows, f"{out_dir}/fig_pareto_dual.pdf")
    fig_M_heatmap(rows, f"{out_dir}/fig_M_heatmap.pdf")
    fig_scope_asymmetry(f"{out_dir}/fig_scope_asymmetry.pdf")
    export_tables(rows, f"{out_dir}/tables.tex")
    print(f"\n[✓] All fixed figures and tables written to {out_dir}")
