
import os, json, time, random, platform, hashlib
from typing import Dict, Any, Optional
import numpy as np

def set_all_seeds(seed: int) -> None:
    # Set seeds across common libs
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch as _torch
        _torch.manual_seed(seed)
        if hasattr(_torch, "cuda"):
            _torch.cuda.manual_seed_all(seed)
        if hasattr(_torch, "backends") and hasattr(_torch.backends, "cudnn"):
            _torch.backends.cudnn.deterministic = True
            _torch.backends.cudnn.benchmark = False
    except Exception:
        pass

def now_ts() -> str:
    return time.strftime("%Y%m%d-%H%M%S")

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def save_json(obj: Dict[str, Any], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)

def sha_short(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:8]

def snapshot_run_info(out_dir: str, extra: Optional[Dict[str, Any]] = None) -> None:
    info = {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "time_start": time.time(),
    }
    if extra:
        info.update(extra)
    save_json(info, os.path.join(out_dir, "run_info.json"))
