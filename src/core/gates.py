
from typing import Dict, List

def absolute_gate(metrics: Dict[str, float], thresholds: Dict[str, float]) -> bool:
    # Accept if all metrics exceed absolute thresholds.
    for m, thr in thresholds.items():
        if m not in metrics or metrics[m] < thr:
            return False
    return True

def delta_gate(prev_metrics: Dict[str, float], new_metrics: Dict[str, float], deltas: Dict[str, float]) -> bool:
    # Accept if metric deltas exceed thresholds.
    for m, thr in deltas.items():
        if (m not in new_metrics) or (m not in prev_metrics):
            return False
        if (new_metrics[m] - prev_metrics[m]) < thr:
            return False
    return True

def metric_availability(decisions_over_slices: List[bool]) -> int:
    # Return 1 if the decision is invariant across evaluation slices (e.g., 30%, 60%, 100%).
    return 1 if all(d == decisions_over_slices[-1] for d in decisions_over_slices) else 0
