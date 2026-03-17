from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import torch
    from torch.utils.data import Dataset
    from torchvision.datasets import VOCDetection, VOCSegmentation
    from torchvision.transforms import functional as TF
    from torchvision.transforms.functional import InterpolationMode

    HAS_TORCHVISION = True
except Exception:
    HAS_TORCHVISION = False


VOC_CLASSES: List[str] = [
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "diningtable",
    "dog",
    "horse",
    "motorbike",
    "person",
    "pottedplant",
    "sheep",
    "sofa",
    "train",
    "tvmonitor",
]
VOC_CLASS_TO_IDX: Dict[str, int] = {name: i + 1 for i, name in enumerate(VOC_CLASSES)}
VOC_NUM_CLASSES = len(VOC_CLASSES) + 1  # + background


def _require_torchvision() -> None:
    if not HAS_TORCHVISION:
        raise RuntimeError("PyTorch/torchvision is required for VOC experiments.")


def _sample_indices(total: int, max_samples: Optional[int], seed: int) -> Sequence[int]:
    if max_samples is None or max_samples >= total:
        return list(range(total))
    if max_samples <= 0:
        return []
    rng = np.random.default_rng(seed)
    idx = rng.permutation(total)[:max_samples]
    return idx.tolist()


def subset_dataset(dataset, max_samples: Optional[int], seed: int):
    _require_torchvision()
    if max_samples is None or max_samples >= len(dataset):
        return dataset
    from torch.utils.data import Subset

    indices = _sample_indices(len(dataset), max_samples=max_samples, seed=seed)
    return Subset(dataset, indices)


def detection_collate_fn(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)


def segmentation_collate_fn(batch):
    images, masks = zip(*batch)
    return torch.stack(images), torch.stack(masks)


class VOCDetectionDataset(Dataset):
    """
    Pascal VOC detection dataset with tensorized targets for torchvision detectors.
    """

    def __init__(
        self,
        root: str,
        year: str = "2012",
        image_set: str = "train",
        download: bool = False,
        include_difficult: bool = False,
    ):
        _require_torchvision()
        self.ds = VOCDetection(root=root, year=year, image_set=image_set, download=download)
        self.include_difficult = bool(include_difficult)

    def __len__(self):
        return len(self.ds)

    def _parse_target(self, raw_target: Dict, image_idx: int, width: int, height: int):
        ann = raw_target.get("annotation", {})
        objects = ann.get("object", [])
        if isinstance(objects, dict):
            objects = [objects]

        boxes: List[List[float]] = []
        labels: List[int] = []
        areas: List[float] = []
        iscrowd: List[int] = []
        for obj in objects:
            difficult = int(obj.get("difficult", 0))
            if difficult and not self.include_difficult:
                continue

            class_name = obj.get("name")
            if class_name not in VOC_CLASS_TO_IDX:
                continue

            bb = obj.get("bndbox", {})
            xmin = float(bb.get("xmin", 0.0)) - 1.0
            ymin = float(bb.get("ymin", 0.0)) - 1.0
            xmax = float(bb.get("xmax", 0.0)) - 1.0
            ymax = float(bb.get("ymax", 0.0)) - 1.0

            xmin = max(0.0, min(xmin, width - 1.0))
            ymin = max(0.0, min(ymin, height - 1.0))
            xmax = max(0.0, min(xmax, width - 1.0))
            ymax = max(0.0, min(ymax, height - 1.0))
            if xmax <= xmin or ymax <= ymin:
                continue

            boxes.append([xmin, ymin, xmax, ymax])
            labels.append(VOC_CLASS_TO_IDX[class_name])
            areas.append((xmax - xmin) * (ymax - ymin))
            iscrowd.append(difficult)

        if boxes:
            boxes_t = torch.tensor(boxes, dtype=torch.float32)
            labels_t = torch.tensor(labels, dtype=torch.int64)
            area_t = torch.tensor(areas, dtype=torch.float32)
            iscrowd_t = torch.tensor(iscrowd, dtype=torch.int64)
        else:
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.int64)
            area_t = torch.zeros((0,), dtype=torch.float32)
            iscrowd_t = torch.zeros((0,), dtype=torch.int64)

        return {
            "boxes": boxes_t,
            "labels": labels_t,
            "image_id": torch.tensor([image_idx], dtype=torch.int64),
            "area": area_t,
            "iscrowd": iscrowd_t,
        }

    def __getitem__(self, idx: int):
        image, raw_target = self.ds[idx]
        width, height = image.size
        image_t = TF.to_tensor(image)
        target = self._parse_target(raw_target, image_idx=idx, width=width, height=height)
        return image_t, target


class VOCSegmentationDataset(Dataset):
    """
    Pascal VOC semantic segmentation dataset.
    """

    def __init__(
        self,
        root: str,
        year: str = "2012",
        image_set: str = "train",
        download: bool = False,
        image_size: Optional[int] = 320,
    ):
        _require_torchvision()
        self.ds = VOCSegmentation(root=root, year=year, image_set=image_set, download=download)
        self.image_size = image_size

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx: int):
        image, mask = self.ds[idx]

        if self.image_size is not None:
            size_hw: Tuple[int, int] = (int(self.image_size), int(self.image_size))
            image = TF.resize(image, size_hw, interpolation=InterpolationMode.BILINEAR)
            mask = TF.resize(mask, size_hw, interpolation=InterpolationMode.NEAREST)

        image_t = TF.to_tensor(image)
        mask_np = np.array(mask, dtype=np.int64)
        mask_t = torch.from_numpy(mask_np)
        return image_t, mask_t
