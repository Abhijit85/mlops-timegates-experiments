from __future__ import annotations

from typing import Dict, Iterable, List, Sequence

import numpy as np
import torch
from torchvision.ops import box_iou


def _ap_from_pr(recalls: np.ndarray, precisions: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def _compute_map50_and_iou(
    predictions: Sequence[Dict],
    targets: Sequence[Dict],
    num_classes: int,
    iou_threshold: float = 0.5,
    score_threshold: float = 0.0,
) -> Dict[str, float]:
    aps: List[float] = []
    matched_ious_global: List[float] = []

    for class_id in range(1, num_classes):
        gt_boxes_by_img: Dict[int, torch.Tensor] = {}
        total_gt = 0
        for img_idx, tgt in enumerate(targets):
            labels = tgt.get("labels", torch.zeros(0, dtype=torch.int64))
            boxes = tgt.get("boxes", torch.zeros((0, 4), dtype=torch.float32))
            keep = labels == class_id
            cls_boxes = boxes[keep]
            gt_boxes_by_img[img_idx] = cls_boxes
            total_gt += int(cls_boxes.shape[0])

        if total_gt == 0:
            continue

        detections = []
        for img_idx, pred in enumerate(predictions):
            labels = pred.get("labels", torch.zeros(0, dtype=torch.int64))
            boxes = pred.get("boxes", torch.zeros((0, 4), dtype=torch.float32))
            scores = pred.get("scores", torch.zeros(0, dtype=torch.float32))
            keep = labels == class_id
            boxes_cls = boxes[keep]
            scores_cls = scores[keep]
            if score_threshold > 0.0:
                keep_score = scores_cls >= score_threshold
                boxes_cls = boxes_cls[keep_score]
                scores_cls = scores_cls[keep_score]
            for box, score in zip(boxes_cls, scores_cls):
                detections.append((float(score), img_idx, box))

        detections.sort(key=lambda x: x[0], reverse=True)
        matched_flags = {i: torch.zeros(len(gt_boxes_by_img[i]), dtype=torch.bool) for i in gt_boxes_by_img}
        tp: List[int] = []
        fp: List[int] = []

        for _, img_idx, box in detections:
            gt_boxes = gt_boxes_by_img.get(img_idx, torch.zeros((0, 4), dtype=torch.float32))
            if gt_boxes.numel() == 0:
                tp.append(0)
                fp.append(1)
                continue

            ious = box_iou(box.unsqueeze(0), gt_boxes).squeeze(0)
            best_iou, best_idx = torch.max(ious, dim=0)
            if best_iou >= iou_threshold and not matched_flags[img_idx][best_idx]:
                matched_flags[img_idx][best_idx] = True
                tp.append(1)
                fp.append(0)
                matched_ious_global.append(float(best_iou))
            else:
                tp.append(0)
                fp.append(1)

        if len(tp) == 0:
            aps.append(0.0)
            continue

        tp_cum = np.cumsum(np.array(tp, dtype=np.float64))
        fp_cum = np.cumsum(np.array(fp, dtype=np.float64))
        recalls = tp_cum / max(total_gt, 1)
        precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
        aps.append(_ap_from_pr(recalls, precisions))

    map50 = float(np.mean(aps)) if aps else 0.0
    mean_iou = float(np.mean(matched_ious_global)) if matched_ious_global else 0.0
    return {"map50": map50, "mean_iou": mean_iou}


def compute_detection_metrics(
    predictions: Sequence[Dict],
    targets: Sequence[Dict],
    metric_names: Iterable[str],
    num_classes: int,
) -> Dict[str, float]:
    base = _compute_map50_and_iou(predictions, targets, num_classes=num_classes)
    out: Dict[str, float] = {}
    for name in metric_names:
        if name == "map50":
            out[name] = base["map50"]
        elif name in ("mean_iou", "box_mean_iou"):
            out[name] = base["mean_iou"]
        else:
            raise ValueError(f"Unknown detection metric: {name}")
    return out


def _stack_masks(x):
    if torch.is_tensor(x):
        return x
    if isinstance(x, (list, tuple)) and len(x) > 0:
        return torch.stack(list(x), dim=0)
    return torch.empty((0, 1, 1), dtype=torch.long)


def _seg_confusion_matrix(
    pred_masks: torch.Tensor,
    true_masks: torch.Tensor,
    num_classes: int,
    ignore_index: int = 255,
) -> torch.Tensor:
    conf = torch.zeros((num_classes, num_classes), dtype=torch.float64)
    for pred, true in zip(pred_masks, true_masks):
        valid = (true != ignore_index) & (true >= 0) & (true < num_classes)
        if valid.sum() == 0:
            continue
        t = true[valid].to(torch.int64)
        p = pred[valid].to(torch.int64).clamp(0, num_classes - 1)
        bins = torch.bincount(num_classes * t + p, minlength=num_classes * num_classes)
        conf += bins.reshape(num_classes, num_classes).to(torch.float64)
    return conf


def compute_segmentation_metrics(
    pred_masks,
    true_masks,
    metric_names: Iterable[str],
    num_classes: int = 21,
    ignore_index: int = 255,
) -> Dict[str, float]:
    pred_t = _stack_masks(pred_masks)
    true_t = _stack_masks(true_masks)
    conf = _seg_confusion_matrix(pred_t, true_t, num_classes=num_classes, ignore_index=ignore_index)

    inter = torch.diag(conf)
    union = conf.sum(dim=1) + conf.sum(dim=0) - inter
    valid = union > 0
    if valid.any():
        miou = float((inter[valid] / union[valid]).mean().item())
    else:
        miou = 0.0
    total = conf.sum()
    pixel_acc = float((inter.sum() / total).item()) if total > 0 else 0.0

    out: Dict[str, float] = {}
    for name in metric_names:
        if name in ("miou", "mean_iou"):
            out[name] = miou
        elif name == "pixel_accuracy":
            out[name] = pixel_acc
        else:
            raise ValueError(f"Unknown segmentation metric: {name}")
    return out

