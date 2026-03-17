"""
BERT-based NLP models for TIMEGATE experiments.

Supports:
  - Token classification (NER)
  - Sequence classification

Training respects time budgets: it stops after max_seconds regardless of epoch.
"""

from __future__ import annotations

import time
from typing import Optional, Tuple

import numpy as np

try:
    import torch
    from torch import nn
    from torch.optim import AdamW
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoModelForTokenClassification,
        get_linear_schedule_with_warmup,
    )

    HAS_NLP_DEPS = True
except ImportError:  # pragma: no cover - exercised via runtime guard
    HAS_NLP_DEPS = False


def _require_nlp_deps() -> None:
    if not HAS_NLP_DEPS:
        raise RuntimeError(
            "NLP experiment dependencies are missing. Install `transformers`, `datasets`, and `torch`."
        )


def build_ner_model(
    model_name: str = "bert-base-uncased",
    num_labels: int = 9,
    cache_dir: Optional[str] = None,
) -> nn.Module:
    _require_nlp_deps()
    return AutoModelForTokenClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        cache_dir=cache_dir,
    )


def build_cls_model(
    model_name: str = "bert-base-uncased",
    num_labels: int = 2,
    cache_dir: Optional[str] = None,
) -> nn.Module:
    _require_nlp_deps()
    return AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        cache_dir=cache_dir,
    )


def _make_dataloader(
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
    model: nn.Module,
    input_ids: np.ndarray,
    attention_mask: np.ndarray,
    labels: np.ndarray,
    lr: float = 2e-5,
    batch_size: int = 16,
    max_epochs: int = 10,
    max_seconds: float = 3600.0,
    warmup_ratio: float = 0.1,
    device: str = "cpu",
) -> Tuple[nn.Module, int, int]:
    _require_nlp_deps()
    if len(labels) == 0 or max_seconds <= 0.0 or max_epochs <= 0:
        return model, 0, 0

    loader = _make_dataloader(input_ids, attention_mask, labels, batch_size=batch_size, shuffle=True)
    target_device = torch.device(device)
    model = model.to(target_device)

    total_steps = max(1, len(loader) * max_epochs)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(warmup_ratio * total_steps),
        num_training_steps=total_steps,
    )

    epochs_done = 0
    steps_done = 0
    started = time.monotonic()

    for _ in range(max_epochs):
        model.train()
        finished_epoch = True
        for batch in loader:
            if (time.monotonic() - started) >= max_seconds:
                finished_epoch = False
                break

            input_ids_batch, attention_mask_batch, labels_batch = [tensor.to(target_device) for tensor in batch]
            optimizer.zero_grad(set_to_none=True)
            outputs = model(
                input_ids=input_ids_batch,
                attention_mask=attention_mask_batch,
                labels=labels_batch,
            )
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            steps_done += 1
        if not finished_epoch:
            break
        epochs_done += 1

    model.eval()
    return model, epochs_done, steps_done


def predict_ner(
    model: nn.Module,
    input_ids: np.ndarray,
    attention_mask: np.ndarray,
    labels: np.ndarray,
    batch_size: int = 32,
    device: str = "cpu",
) -> Tuple[list, list]:
    _require_nlp_deps()
    loader = _make_dataloader(input_ids, attention_mask, labels, batch_size=batch_size, shuffle=False)
    target_device = torch.device(device)
    model = model.to(target_device)
    model.eval()

    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch in loader:
            b_input_ids, b_attn_mask, b_labels = [tensor.to(target_device) for tensor in batch]
            outputs = model(input_ids=b_input_ids, attention_mask=b_attn_mask)
            preds = torch.argmax(outputs.logits, dim=-1).cpu().numpy()
            labels_np = b_labels.cpu().numpy()

            for pred_seq, label_seq in zip(preds, labels_np):
                pred_tags = []
                true_tags = []
                for pred_id, label_id in zip(pred_seq, label_seq):
                    if label_id == -100:
                        continue
                    pred_tags.append(int(pred_id))
                    true_tags.append(int(label_id))
                all_preds.append(pred_tags)
                all_labels.append(true_tags)

    return all_labels, all_preds


def predict_cls(
    model: nn.Module,
    input_ids: np.ndarray,
    attention_mask: np.ndarray,
    batch_size: int = 32,
    device: str = "cpu",
) -> np.ndarray:
    _require_nlp_deps()
    loader = _make_dataloader(input_ids, attention_mask, labels=None, batch_size=batch_size, shuffle=False)
    target_device = torch.device(device)
    model = model.to(target_device)
    model.eval()

    preds = []
    with torch.no_grad():
        for batch in loader:
            batch = [tensor.to(target_device) for tensor in batch]
            logits = model(input_ids=batch[0], attention_mask=batch[1]).logits
            preds.append(torch.argmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(preds, axis=0) if preds else np.array([], dtype=int)
