
from dataclasses import dataclass

@dataclass
class ScopeCalib:
    labels_per_hour: float = 1000.0
    iters_per_second: float = 10.0
    eval_rows_per_second: float = 5000.0
    eval_samples_per_sec: float = 400.0  # for vision

def label_capacity(hours: float, calib: ScopeCalib) -> int:
    return int(max(0.0, hours) * calib.labels_per_hour + 1e-9)

def train_iterations(seconds: float, calib: ScopeCalib) -> int:
    return int(max(0.0, seconds) * calib.iters_per_second + 1e-9)

def eval_capacity(seconds: float, calib: ScopeCalib, vision: bool = False) -> int:
    rate = calib.eval_samples_per_sec if vision else calib.eval_rows_per_second
    return int(max(0.0, seconds) * rate + 1e-9)
