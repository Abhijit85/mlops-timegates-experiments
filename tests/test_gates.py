
from core.gates import absolute_gate, delta_gate, metric_availability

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
