from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

from .utils import ensure_dir


@dataclass
class BuildState:
    task: str
    build_id: str
    producer: Dict[str, Any]
    system: Dict[str, Any]
    datasets: Dict[str, Any]
    time_window: Dict[str, Any]
    metrics: Dict[str, float]
    prev_metrics: Dict[str, float]
    promoted: bool


class BuildRegistry:
    """Simple JSON registry that tracks ⟨P,S,D,Tᵐˡ⟩ artifacts per build."""

    def __init__(self, path: str = "artifacts/registry/build_states.json"):
        self.path = path
        ensure_dir(os.path.dirname(path))
        self._entries: List[Dict[str, Any]] = self._load()

    def _load(self) -> List[Dict[str, Any]]:
        if os.path.isfile(self.path):
            with open(self.path, "r", encoding="utf-8") as f:
                try:
                    return json.load(f)
                except json.JSONDecodeError:
                    return []
        return []

    def latest(self, task: str, promoted_only: bool = True) -> Optional[BuildState]:
        for entry in reversed(self._entries):
            if entry.get("task") != task:
                continue
            if promoted_only and not entry.get("promoted", False):
                continue
            return BuildState(**entry)
        return None

    def record(self, state: BuildState) -> None:
        entry = asdict(state)
        entry["task"] = state.task
        # Remove potential non-serializable entries (best effort)
        def _sanitize(obj):
            if isinstance(obj, dict):
                return {k: _sanitize(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_sanitize(v) for v in obj]
            if isinstance(obj, (int, float, str, bool)) or obj is None:
                return obj
            return str(obj)

        entry = _sanitize(entry)
        self._entries.append(entry)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self._entries, f, indent=2, sort_keys=False)

