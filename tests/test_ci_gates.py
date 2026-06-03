import pytest

from core.ci_gates import CIGate, CIWidthStoppingGate


def test_ci_gate_promotes_when_lower_bound_exceeds_threshold():
    gate = CIGate(theta=0.80, alpha=0.05, method="wilson")
    result = gate.decide_stream([1] * 100, min_n=5, max_n=100)

    assert result.decision == "promote"
    assert result.n_used < 100
    assert result.correct == result.n_used
    assert result.ci.lo > 0.80
    assert result.method == "ci-wilson"


def test_ci_gate_holds_when_upper_bound_is_below_threshold():
    gate = CIGate(theta=0.80, alpha=0.05, method="clopper-pearson")
    result = gate.decide_stream([0] * 100, min_n=5, max_n=100)

    assert result.decision == "hold"
    assert result.n_used < 100
    assert result.correct == 0
    assert result.ci.hi < 0.80
    assert result.method == "ci-clopper-pearson"


def test_ci_gate_falls_back_to_point_estimate_at_max_n():
    gate = CIGate(theta=0.50, alpha=0.05, method="wilson")
    result = gate.decide_stream([1, 0, 1, 0], min_n=10, max_n=4)

    assert result.decision == "promote"
    assert result.n_used == 4
    assert result.correct == 2
    assert result.ci.point == 0.5


def test_ci_width_stopping_uses_target_width():
    gate = CIWidthStoppingGate(theta=0.80, target_width=0.40, alpha=0.05, min_n=5)
    result = gate.decide_stream([1] * 100, max_n=100)

    assert result.decision == "promote"
    assert result.n_used >= 5
    assert result.ci.hi - result.ci.lo <= 0.40
    assert result.method == "ci-width"


def test_ci_gate_rejects_unknown_method():
    with pytest.raises(ValueError, match="Unsupported CI method"):
        CIGate(theta=0.8, method="normal")
