
from core.gates import (
    absolute_gate,
    delta_gate,
    metric_availability,
    gate_abs_timebounded,
    gate_rel_timebounded,
)
from core.time_budget import PlanResult

def test_absolute_gate():
    assert absolute_gate({"f1": 0.9}, {"f1": 0.8}) is True
    assert absolute_gate({"f1": 0.7}, {"f1": 0.8}) is False

def test_delta_gate():
    assert delta_gate({"f1": 0.7}, {"f1": 0.72}, {"f1": 0.01}) is True
    assert delta_gate({"f1": 0.7}, {"f1": 0.705}, {"f1": 0.01}) is False

def test_metric_availability():
    assert metric_availability([True, True, True]) == 1
    assert metric_availability([False, False, False]) == 1
    assert metric_availability([True, False, True]) == 0

def _plan(feasible: bool) -> PlanResult:
    return PlanResult(
        feasible=feasible,
        delta_tau=1.0,
        total_cost=1.0,
        required_cost=0.5,
        optional_cost=0.5,
        selected_required=["req"],
        selected_optional=["opt"],
        budgets={"label": 0.5, "train": 0.5},
    )

def test_gate_abs_timebounded():
    plan = _plan(True)
    assert gate_abs_timebounded({"f1": 0.9}, {"f1": 0.8}, plan) is True
    plan_bad = _plan(False)
    assert gate_abs_timebounded({"f1": 0.9}, {"f1": 0.8}, plan_bad) is False

def test_gate_rel_timebounded():
    plan = _plan(True)
    prev = {"f1": 0.7}
    new = {"f1": 0.75}
    assert gate_rel_timebounded(prev, new, {"f1": 0.01}, plan) is True
    plan_bad = _plan(False)
    assert gate_rel_timebounded(prev, new, {"f1": 0.01}, plan_bad) is False
