import pytest


def test_detection_metrics_perfect_map50():
    torch = pytest.importorskip("torch")
    from core.metrics_voc import compute_detection_metrics

    preds = [
        {
            "boxes": torch.tensor([[10.0, 10.0, 20.0, 20.0]], dtype=torch.float32),
            "labels": torch.tensor([1], dtype=torch.int64),
            "scores": torch.tensor([0.99], dtype=torch.float32),
        }
    ]
    gts = [
        {
            "boxes": torch.tensor([[10.0, 10.0, 20.0, 20.0]], dtype=torch.float32),
            "labels": torch.tensor([1], dtype=torch.int64),
        }
    ]

    m = compute_detection_metrics(preds, gts, ["map50", "mean_iou"], num_classes=3)
    assert m["map50"] == pytest.approx(1.0, abs=1e-6)
    assert m["mean_iou"] == pytest.approx(1.0, abs=1e-6)


def test_detection_metrics_empty_predictions():
    torch = pytest.importorskip("torch")
    from core.metrics_voc import compute_detection_metrics

    preds = [{"boxes": torch.zeros((0, 4)), "labels": torch.zeros((0,), dtype=torch.int64), "scores": torch.zeros((0,))}]
    gts = [{"boxes": torch.tensor([[0.0, 0.0, 5.0, 5.0]]), "labels": torch.tensor([1], dtype=torch.int64)}]
    m = compute_detection_metrics(preds, gts, ["map50"], num_classes=3)
    assert m["map50"] == pytest.approx(0.0, abs=1e-6)


def test_segmentation_metrics_miou():
    torch = pytest.importorskip("torch")
    from core.metrics_voc import compute_segmentation_metrics

    true_masks = torch.tensor([[[0, 1], [1, 1]]], dtype=torch.int64)
    pred_masks = torch.tensor([[[0, 0], [1, 1]]], dtype=torch.int64)
    m = compute_segmentation_metrics(pred_masks, true_masks, ["miou", "pixel_accuracy"], num_classes=2)

    expected_miou = (0.5 + (2.0 / 3.0)) / 2.0
    assert m["miou"] == pytest.approx(expected_miou, abs=1e-6)
    assert m["pixel_accuracy"] == pytest.approx(0.75, abs=1e-6)

