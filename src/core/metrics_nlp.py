from __future__ import annotations

from typing import Dict, List

from sklearn import metrics as skm


def accuracy(y_true, y_pred) -> float:
    return float(skm.accuracy_score(y_true, y_pred))


def f1_macro(y_true, y_pred) -> float:
    return float(skm.f1_score(y_true, y_pred, average="macro"))


METRIC_FUNS = {
    "accuracy": accuracy,
    "f1_macro": f1_macro,
}


def compute_cls_metrics(y_true, y_pred, names: List[str]) -> Dict[str, float]:
    metrics: Dict[str, float] = {}
    for name in names:
        fn = METRIC_FUNS.get(name)
        if fn is None:
            raise ValueError(f"Unknown NLP classification metric: {name}")
        metrics[name] = fn(y_true, y_pred)
    return metrics
