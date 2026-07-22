#!/usr/bin/env python3
"""Paper-ready summary of theta sweeps, robust to the single-theta trap."""

from __future__ import annotations

import argparse
from typing import Dict, Optional

import numpy as np
import pandas as pd


def _region_gap(df: pd.DataFrame, lo: float, hi: float, base: str, treat: str, metric: str) -> Optional[float]:
    reg = df[(df["oracle_promote_rate"] >= lo) & (df["oracle_promote_rate"] <= hi)]
    if reg.empty:
        return None
    piv = reg.pivot_table(index="theta", columns="method", values=metric)
    if base not in piv or treat not in piv:
        return None
    diff = (piv[treat] - piv[base]).dropna()
    return float(diff.mean()) if len(diff) else None


def _hardest_theta(df: pd.DataFrame) -> float:
    opr = df.groupby("theta")["oracle_promote_rate"].first()
    return float((opr - 0.5).abs().idxmin())


def summarize_one(
    name: str,
    df: pd.DataFrame,
    deployed_theta: float,
    lo: float,
    hi: float,
    base: str,
    treat: str,
    seed_df: Optional[pd.DataFrame],
) -> Dict[str, object]:
    reg = df[(df["oracle_promote_rate"] >= lo) & (df["oracle_promote_rate"] <= hi)]
    hard_thetas = sorted(reg["theta"].unique().tolist())
    hard_lo = min(hard_thetas) if hard_thetas else float("nan")
    hard_hi = max(hard_thetas) if hard_thetas else float("nan")
    dist = min(abs(t - deployed_theta) for t in hard_thetas) if hard_thetas else float("nan")

    agree_gap = _region_gap(df, lo, hi, base, treat, "agreement")
    silent_gap = _region_gap(df, lo, hi, base, treat, "silent_mispromote")

    agree_sd = silent_sd = None
    n_seeds = 0
    if seed_df is not None:
        seed_col = None
        for candidate in ["seed", "seed_offset"]:
            if candidate in seed_df.columns:
                seed_col = candidate
                break
        if seed_col is not None:
            a_gaps, s_gaps = [], []
            for _, g in seed_df.groupby(seed_col):
                a = _region_gap(g, lo, hi, base, treat, "agreement")
                s = _region_gap(g, lo, hi, base, treat, "silent_mispromote")
                if a is not None:
                    a_gaps.append(a)
                if s is not None:
                    s_gaps.append(s)
            n_seeds = len(a_gaps)
            if n_seeds > 1:
                agree_sd = float(np.std(a_gaps, ddof=1))
                silent_sd = float(np.std(s_gaps, ddof=1))

    return {
        "dataset": name,
        "deployed_theta": deployed_theta,
        "hard_theta_lo": round(hard_lo, 4),
        "hard_theta_hi": round(hard_hi, 4),
        "dist_to_deployed": round(dist, 4) if dist == dist else float("nan"),
        "n_hard_points": len(hard_thetas),
        "agree_gap": round(agree_gap, 4) if agree_gap is not None else float("nan"),
        "agree_gap_sd": round(agree_sd, 4) if agree_sd is not None else float("nan"),
        "silent_gap": round(silent_gap, 4) if silent_gap is not None else float("nan"),
        "silent_gap_sd": round(silent_sd, 4) if silent_sd is not None else float("nan"),
        "hardest_theta": round(_hardest_theta(df), 4),
        "n_seeds": n_seeds,
    }


def to_latex(rows: pd.DataFrame, base: str, treat: str) -> str:
    def fmt(v, sd):
        if v != v:
            return "--"
        s = f"{v:+.3f}"
        if sd == sd:
            s += f" $\\pm$ {sd:.3f}"
        return s

    lines = [
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Dataset & Deployed $\theta$ & Hard $\theta$ (dist.) & "
        rf"$\Delta$Agree ({treat}$-${base}) & $\Delta$Silent \\",
        r"\midrule",
    ]
    for _, r in rows.iterrows():
        hard = f"{r['hard_theta_lo']:.2f}--{r['hard_theta_hi']:.2f} ({r['dist_to_deployed']:.2f})"
        lines.append(
            f"{r['dataset']} & {r['deployed_theta']:.2f} & {hard} & "
            f"{fmt(r['agree_gap'], r['agree_gap_sd'])} & "
            f"{fmt(r['silent_gap'], r['silent_gap_sd'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def _parse_kv(spec: str, n: int):
    parts = spec.split(":")
    if len(parts) != n:
        raise argparse.ArgumentTypeError(f"expected {n} colon-separated fields: {spec}")
    return parts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sweep", action="append", required=True, help="NAME:CSV:DEPLOYED_THETA (repeatable)")
    ap.add_argument("--multiseed", action="append", default=[], help="NAME:CSV with a seed column (repeatable)")
    ap.add_argument("--hard-lo", type=float, default=0.35)
    ap.add_argument("--hard-hi", type=float, default=0.65)
    ap.add_argument("--baseline", default="timegate")
    ap.add_argument("--treatment", default="ppi++")
    ap.add_argument("--out", default=None)
    ap.add_argument("--latex", action="store_true")
    args = ap.parse_args()

    seed_map = {}
    for spec in args.multiseed:
        name, csv = _parse_kv(spec, 2)
        seed_map[name] = pd.read_csv(csv)

    rows = []
    for spec in args.sweep:
        name, csv, dth = _parse_kv(spec, 3)
        df = pd.read_csv(csv)
        rows.append(summarize_one(name, df, float(dth), args.hard_lo, args.hard_hi, args.baseline, args.treatment, seed_map.get(name)))
    out = pd.DataFrame(rows)

    print(
        f"Hard region: oracle promote-rate in [{args.hard_lo}, {args.hard_hi}]; "
        f"gap = {args.treatment} - {args.baseline} (positive favors {args.treatment})\n"
    )
    show = [
        "dataset",
        "deployed_theta",
        "hard_theta_lo",
        "hard_theta_hi",
        "dist_to_deployed",
        "n_hard_points",
        "agree_gap",
        "agree_gap_sd",
        "silent_gap",
        "silent_gap_sd",
        "n_seeds",
    ]
    print(out[show].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(
        "\nReading guide: agree_gap > 0 favors the treatment; if |agree_gap| < agree_gap_sd "
        "the separation is within seed noise. Small dist_to_deployed means the hard region "
        "is a realistic operating point."
    )

    if args.latex:
        print("\n% --- LaTeX ---")
        print(to_latex(out, args.baseline, args.treatment))
    if args.out:
        out.to_csv(args.out, index=False)
        print(f"\nsaved -> {args.out}")


if __name__ == "__main__":
    main()
