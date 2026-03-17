from __future__ import annotations

import time
from typing import Tuple

import numpy as np

try:
    import torch
    from torch.optim import AdamW
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import AutoModelForSequenceClassification

    HAS_NLP_DEPS = True
except ImportError:  # pragma: no cover - exercised via runtime guard
    HAS_NLP_DEPS = False


def _require_nlp_deps() -> None:
    if not HAS_NLP_DEPS:
        raise RuntimeError(
            "NLP experiment dependencies are missing. Install `transformers`, `datasets`, and `torch`."
        )


def build_cls_model(model_name: str, num_labels: int, cache_dir: str | None = None):
    _require_nlp_deps()
    return AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        cache_dir=cache_dir,
    )


def _to_loader(
    input_ids: np.ndarray,
    attention_mask: np.ndarray,
    labels: np.ndarray | None,
    batch_size: int,
    shuffle: bool,
):
    _require_nlp_deps()
    tensors = [
        torch.tensor(input_ids, dtype=torch.long),
        torch.tensor(attention_mask, dtype=torch.long),
    ]
    if labels is not None:
        tensors.append(torch.tensor(labels, dtype=torch.long))
    dataset = TensorDataset(*tensors)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def train_nlp_with_time_budget(
    model,
    input_ids: np.ndarray,
    attention_mask: np.ndarray,
    labels: np.ndarray,
    lr: float,
    batch_size: int,
    max_epochs: int,
    max_seconds: float,
    device: str = "cpu",
) -> Tuple[object, int, int]:
    _require_nlp_deps()
    if len(labels) == 0 or max_seconds <= 0.0 or max_epochs <= 0:
        return model, 0, 0

    loader = _to_loader(input_ids, attention_mask, labels, batch_size=batch_size, shuffle=True)
    optimizer = AdamW(model.parameters(), lr=lr)
    target_device = torch.device(device)
    model.to(target_device)
    model.train()

    epochs_done = 0
    steps_done = 0
    started = time.monotonic()

    for _ in range(max_epochs):
        finished_epoch = True
        for batch in loader:
            if (time.monotonic() - started) >= max_seconds:
                finished_epoch = False
                break

            batch = [tensor.to(target_device) for tensor in batch]
            optimizer.zero_grad(set_to_none=True)
            outputs = model(
                input_ids=batch[0],
                attention_mask=batch[1],
                labels=batch[2],
            )
            outputs.loss.backward()
            optimizer.step()
            steps_done += 1
        if not finished_epoch:
            break
        epochs_done += 1

    model.eval()
    return model, epochs_done, steps_done


def predict_cls(
    model,
    input_ids: np.ndarray,
    attention_mask: np.ndarray,
    batch_size: int,
    device: str = "cpu",
) -> np.ndarray:
    _require_nlp_deps()
    loader = _to_loader(input_ids, attention_mask, labels=None, batch_size=batch_size, shuffle=False)
    target_device = torch.device(device)
    model.to(target_device)
    model.eval()

    preds = []
    with torch.no_grad():
        for batch in loader:
            batch = [tensor.to(target_device) for tensor in batch]
            logits = model(input_ids=batch[0], attention_mask=batch[1]).logits
            preds.append(torch.argmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(preds, axis=0) if preds else np.array([], dtype=int)
