from core.metrics_nlp import compute_cls_metrics


def test_compute_cls_metrics_accuracy_and_macro_f1():
    metrics = compute_cls_metrics([0, 1, 1, 0], [0, 1, 0, 0], ["accuracy", "f1_macro"])
    assert metrics["accuracy"] == 0.75
    assert round(metrics["f1_macro"], 4) == 0.7333
