#!/usr/bin/env python3
"""Continual-adaptation drift stream using folktables ACS Income.

The reviewer critique is that a 100-cycle simulation drawn from one model-run
pool can make near-zero mis-promotion an artifact of construction. This script
creates a real drift stream:

* cycles iterate over (state, year) ACS PUMS splits;
* each cycle retrains on that period's training fold;
* evaluation logs use the same JSONL schema as `benchmark_cycle_runner.py`.

Folktables and ACS downloads are required only when `run_acs_stream` is called.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List

import numpy as np


def _try_import_folktables():
    try:
        from folktables import ACSDataSource, ACSIncome  # type: ignore

        return ACSDataSource, ACSIncome
    except Exception as exc:
        raise RuntimeError(
            "Install folktables: pip install folktables. "
            "It downloads ACS PUMS data on first call."
        ) from exc


@dataclass(frozen=True)
class ACSCycleSpec:
    cycle_id: int
    year: int
    state: str
    horizon: str = "1-Year"
    survey: str = "person"


def acs_cycles_default(
    years=(2014, 2015, 2016, 2017, 2018),
    states=("CA", "TX", "NY", "FL", "PA"),
) -> List[ACSCycleSpec]:
    """Return a grid over years and states, with one cycle per pair."""
    out = []
    cycle_id = 0
    for year in years:
        for state in states:
            out.append(ACSCycleSpec(cycle_id=cycle_id, year=year, state=state))
            cycle_id += 1
    return out


def run_acs_stream(
    cycles: Iterable[ACSCycleSpec],
    output_jsonl: str,
    theta: float = 0.78,
    train_frac: float = 0.7,
    seed: int = 0,
) -> None:
    """Fit XGBoost per ACS cycle, evaluate on validation fold, and log JSONL."""
    import xgboost as xgb
    from sklearn.model_selection import train_test_split

    ACSDataSource, ACSIncome = _try_import_folktables()
    os.makedirs(os.path.dirname(output_jsonl) or ".", exist_ok=True)

    with open(output_jsonl, "w") as fh:
        for cycle in cycles:
            source = ACSDataSource(
                survey_year=cycle.year,
                horizon=cycle.horizon,
                survey=cycle.survey,
            )
            data = source.get_data(states=[cycle.state], download=True)
            features, labels, _ = ACSIncome.df_to_numpy(data)
            x_train, x_val, y_train, y_val = train_test_split(
                features,
                labels,
                train_size=train_frac,
                random_state=seed,
            )

            clf = xgb.XGBClassifier(
                n_estimators=400,
                max_depth=6,
                learning_rate=0.05,
                n_jobs=4,
                eval_metric="logloss",
            )
            clf.fit(x_train, y_train)
            probs = clf.predict_proba(x_val)
            preds = probs.argmax(axis=1)
            full_acc = float((preds == y_val).mean())
            full_decision = "promote" if full_acc >= theta else "hold"

            record = {
                "cycle_id": cycle.cycle_id,
                "benchmark": "acs_income",
                "year": cycle.year,
                "state": cycle.state,
                "theta": theta,
                "cycle_seed": seed,
                "predictions": preds.astype(int).tolist(),
                "labels": y_val.astype(int).tolist(),
                "probs": probs.astype(float).tolist(),
                "full_acc": full_acc,
                "full_decision": full_decision,
                "n_train": int(len(y_train)),
                "n_val": int(len(y_val)),
            }
            fh.write(json.dumps(record) + "\n")
            fh.flush()


def measure_drift(streams: List[Dict[str, Any]]) -> List[float]:
    """Compute consecutive-cycle L1 distances between label distributions."""
    out = [0.0]
    prev = None
    for cycle in streams:
        labels = np.asarray(cycle["labels"], dtype=int)
        counts = np.bincount(labels)
        distribution = counts / len(labels)
        if prev is not None:
            n_classes = max(len(distribution), len(prev))
            current = np.zeros(n_classes)
            prior = np.zeros(n_classes)
            current[: len(distribution)] = distribution
            prior[: len(prev)] = prev
            out.append(float(np.abs(current - prior).sum()))
        prev = distribution
    return out


if __name__ == "__main__":
    cycles = acs_cycles_default()
    print(
        f"Will run {len(cycles)} ACS cycles across "
        f"{len({cycle.year for cycle in cycles})} years and "
        f"{len({cycle.state for cycle in cycles})} states."
    )
