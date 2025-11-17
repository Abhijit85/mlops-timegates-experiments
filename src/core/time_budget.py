from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence


@dataclass
class StepDef:
    """Represents a required or optional pipeline step with its budget and cost."""

    name: str
    kind: str
    budget_hours: float
    cost_setup: float
    cost_exec: float
    gain: float = 1.0
    optional: bool = False

    @property
    def cost_total(self) -> float:
        return max(0.0, self.cost_setup + self.cost_exec)


@dataclass
class PlanResult:
    feasible: bool
    delta_tau: float
    total_cost: float
    required_cost: float
    optional_cost: float
    selected_required: List[str] = field(default_factory=list)
    selected_optional: List[str] = field(default_factory=list)
    budgets: Dict[str, float] = field(default_factory=dict)

    def is_step_selected(self, step_name: str) -> bool:
        return (step_name in self.selected_required) or (step_name in self.selected_optional)


def _normalize_steps(items: Sequence[Dict], optional: bool) -> List[StepDef]:
    defs: List[StepDef] = []
    for item in items:
        cost = item.get("cost", {})
        defs.append(
            StepDef(
                name=item["name"],
                kind=item.get("kind", "train"),
                budget_hours=float(item.get("budget_hours", 0.0)),
                cost_setup=float(cost.get("setup", 0.0)),
                cost_exec=float(cost.get("exec", 0.0)),
                gain=float(item.get("gain", 1.0)),
                optional=optional,
            )
        )
    return defs


def _aggregate_budgets(steps: Sequence[StepDef]) -> Dict[str, float]:
    budgets: Dict[str, float] = {}
    for step in steps:
        budgets[step.kind] = budgets.get(step.kind, 0.0) + max(0.0, step.budget_hours)
    return budgets


def _greedy_select_optional(steps: Sequence[StepDef], remaining_budget: float) -> List[StepDef]:
    if remaining_budget <= 0.0:
        return []
    # Greedy by gain density; fall back to cheapest if gain is zero.
    sorted_steps = sorted(
        steps,
        key=lambda s: ((s.gain / s.cost_total) if s.cost_total > 0 else float("inf")),
        reverse=True,
    )
    selected: List[StepDef] = []
    for step in sorted_steps:
        if step.cost_total <= remaining_budget + 1e-9:
            selected.append(step)
            remaining_budget -= step.cost_total
    return selected


def plan_time_budget(
    delta_tau: float,
    steps_cfg: Optional[Dict] = None,
    fallback_budgets: Optional[Dict[str, float]] = None,
) -> PlanResult:
    """
    Decide which optional steps can run under the Δτ window.
    When no explicit steps are provided, fallback to legacy tau_* budgets.
    """
    if steps_cfg is None:
        fallback_budgets = fallback_budgets or {}
        tau_label = float(fallback_budgets.get("tau_label_hours", 0.0))
        tau_train = float(fallback_budgets.get("tau_train_hours", 0.0))
        tau_eval = float(fallback_budgets.get("tau_eval_hours", 0.0))
        total_cost = tau_label + tau_train + tau_eval
        feasible = total_cost <= delta_tau + 1e-9
        budgets = {"label": tau_label, "train": tau_train, "eval": tau_eval}
        return PlanResult(
            feasible=feasible,
            delta_tau=delta_tau,
            total_cost=total_cost,
            required_cost=total_cost,
            optional_cost=0.0,
            selected_required=[],
            selected_optional=[],
            budgets=budgets,
        )

    required_defs = _normalize_steps(steps_cfg.get("required", []), optional=False)
    optional_defs = _normalize_steps(steps_cfg.get("optional", []), optional=True)
    required_cost = sum(step.cost_total for step in required_defs)
    feasible = required_cost <= delta_tau + 1e-9
    remaining = max(0.0, delta_tau - required_cost)
    selected_optional = _greedy_select_optional(optional_defs, remaining)
    optional_cost = sum(step.cost_total for step in selected_optional)
    total_cost = required_cost + optional_cost
    selected_steps = required_defs + selected_optional
    budgets = _aggregate_budgets(selected_steps)
    return PlanResult(
        feasible=feasible,
        delta_tau=delta_tau,
        total_cost=total_cost,
        required_cost=required_cost,
        optional_cost=optional_cost,
        selected_required=[s.name for s in required_defs],
        selected_optional=[s.name for s in selected_optional],
        budgets=budgets,
    )

