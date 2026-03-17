from __future__ import annotations

import time
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from torch import nn, optim


def _to_device_detection_targets(targets: List[Dict], device: str) -> List[Dict]:
    moved = []
    for tgt in targets:
        out = {}
        for k, v in tgt.items():
            out[k] = v.to(device) if hasattr(v, "to") else v
        moved.append(out)
    return moved


def build_detection_model(num_classes: int, model_name: str = "fasterrcnn_mobilenet_v3_large_320_fpn"):
    from torchvision.models.detection import (
        fasterrcnn_mobilenet_v3_large_320_fpn,
        fasterrcnn_resnet50_fpn,
    )
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    if model_name == "fasterrcnn_mobilenet_v3_large_320_fpn":
        model = fasterrcnn_mobilenet_v3_large_320_fpn(weights=None, weights_backbone=None)
    elif model_name == "fasterrcnn_resnet50_fpn":
        model = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None)
    else:
        raise ValueError(f"Unsupported detection model: {model_name}")

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def train_detection_with_time_budget(
    model: nn.Module,
    train_loader,
    lr: float,
    weight_decay: float,
    max_epochs: int,
    max_seconds: float,
    device: str = "cpu",
) -> Tuple[nn.Module, int, int]:
    model = model.to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    start = time.time()
    epochs_done = 0
    steps_done = 0

    for epoch in range(max_epochs):
        model.train()
        for images, targets in train_loader:
            images = [img.to(device) for img in images]
            targets = _to_device_detection_targets(targets, device)

            loss_dict = model(images, targets)
            loss = sum(v for v in loss_dict.values())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            steps_done += 1

            if (time.time() - start) >= max_seconds:
                return model, epochs_done + (1 if steps_done > 0 else 0), steps_done
        epochs_done += 1
    return model, epochs_done, steps_done


def predict_detection(model: nn.Module, loader, device: str = "cpu", max_samples: int | None = None):
    model = model.to(device)
    model.eval()
    preds: List[Dict] = []
    gts: List[Dict] = []

    with torch.no_grad():
        for images, targets in loader:
            images_device = [img.to(device) for img in images]
            outputs = model(images_device)
            for out, tgt in zip(outputs, targets):
                pred_item = {k: v.detach().cpu() if hasattr(v, "detach") else v for k, v in out.items()}
                gt_item = {k: v.detach().cpu() if hasattr(v, "detach") else v for k, v in tgt.items()}
                preds.append(pred_item)
                gts.append(gt_item)
                if max_samples is not None and len(preds) >= max_samples:
                    return preds, gts
    return preds, gts


def build_segmentation_model(num_classes: int, model_name: str = "fcn_resnet50"):
    from torchvision.models.segmentation import deeplabv3_resnet50, fcn_resnet50

    if model_name == "fcn_resnet50":
        model = fcn_resnet50(weights=None, weights_backbone=None, num_classes=num_classes)
    elif model_name == "deeplabv3_resnet50":
        model = deeplabv3_resnet50(weights=None, weights_backbone=None, num_classes=num_classes)
    else:
        raise ValueError(f"Unsupported segmentation model: {model_name}")
    return model


def train_segmentation_with_time_budget(
    model: nn.Module,
    train_loader,
    lr: float,
    weight_decay: float,
    max_epochs: int,
    max_seconds: float,
    device: str = "cpu",
    ignore_index: int = 255,
) -> Tuple[nn.Module, int, int]:
    model = model.to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    start = time.time()
    epochs_done = 0
    steps_done = 0

    for epoch in range(max_epochs):
        model.train()
        for images, masks in train_loader:
            images = images.to(device)
            masks = masks.to(device)

            out = model(images)["out"]
            loss = F.cross_entropy(out, masks, ignore_index=ignore_index)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            steps_done += 1

            if (time.time() - start) >= max_seconds:
                return model, epochs_done + (1 if steps_done > 0 else 0), steps_done
        epochs_done += 1
    return model, epochs_done, steps_done


def predict_segmentation(model: nn.Module, loader, device: str = "cpu", max_samples: int | None = None):
    model = model.to(device)
    model.eval()
    preds_all = []
    masks_all = []
    seen = 0

    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            logits = model(images)["out"]
            preds = logits.argmax(dim=1).cpu()
            masks = masks.cpu()

            if max_samples is not None and seen + preds.shape[0] > max_samples:
                keep = max_samples - seen
                preds = preds[:keep]
                masks = masks[:keep]

            preds_all.append(preds)
            masks_all.append(masks)
            seen += preds.shape[0]
            if max_samples is not None and seen >= max_samples:
                break

    if preds_all:
        return torch.cat(preds_all, dim=0), torch.cat(masks_all, dim=0)
    return torch.empty((0, 1, 1), dtype=torch.long), torch.empty((0, 1, 1), dtype=torch.long)

