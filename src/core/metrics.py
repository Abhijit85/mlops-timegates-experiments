
from typing import Dict, List
from sklearn import metrics as skm

def f1_binary(y_true, y_pred) -> float:
    return float(skm.f1_score(y_true, y_pred))

def f1_macro(y_true, y_pred) -> float:
    return float(skm.f1_score(y_true, y_pred, average="macro"))

def accuracy(y_true, y_pred) -> float:
    return float(skm.accuracy_score(y_true, y_pred))

METRIC_FUNS = {
    "f1_binary": f1_binary,
    "f1_macro": f1_macro,
    "accuracy": accuracy,
}

def compute_metrics(y_true, y_pred, names: List[str]) -> Dict[str, float]:
    out = {}
    for name in names:
        fn = METRIC_FUNS.get(name)
        if fn is None:
            raise ValueError(f"Unknown metric: {name}")
        out[name] = fn(y_true, y_pred)
    return out
