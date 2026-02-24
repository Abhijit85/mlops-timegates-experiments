"""
BERT-based NLP models for TIMEGATE experiments.

Supports:
  - Token classification (NER) via BertForTokenClassification
  - Sequence classification via BertForSequenceClassification

Training respects time budgets: stops after max_seconds regardless of epoch.
"""

from __future__ import annotations

import time
from typing import Dict, Optional, Tuple

import numpy as np

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import (
        BertForTokenClassification,
        BertForSequenceClassification,
        AdamW,
        get_linear_schedule_with_warmup,
    )
    HAS_TORCH_NLP = True
except ImportError:
    HAS_TORCH_NLP = False


def _make_dataloader(input_ids, attention_mask, labels, batch_size: int, shuffle: bool):
    ds = TensorDataset(
        torch.tensor(input_ids, dtype=torch.long),
        torch.tensor(attention_mask, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


# ── Model builders ───────────────────────────────────────────────────────────

def build_ner_model(
    model_name: str = "bert-base-uncased",
    num_labels: int = 9,
    cache_dir: Optional[str] = None,
) -> nn.Module:
    if not HAS_TORCH_NLP:
        raise RuntimeError("Install torch + transformers for NLP models.")
    return BertForTokenClassification.from_pretrained(
        model_name, num_labels=num_labels, cache_dir=cache_dir,
    )


def build_cls_model(
    model_name: str = "bert-base-uncased",
    num_labels: int = 2,
    cache_dir: Optional[str] = None,
) -> nn.Module:
    if not HAS_TORCH_NLP:
        raise RuntimeError("Install torch + transformers for NLP models.")
    return BertForSequenceClassification.from_pretrained(
        model_name, num_labels=num_labels, cache_dir=cache_dir,
    )


# ── Training with time budget ────────────────────────────────────────────────

def train_nlp_with_time_budget(
    model: nn.Module,
    train_input_ids: np.ndarray,
    train_attention_mask: np.ndarray,
    train_labels: np.ndarray,
    lr: float = 2e-5,
    batch_size: int = 16,
    max_epochs: int = 10,
    max_seconds: float = 3600.0,
    warmup_ratio: float = 0.1,
    device: str = "cpu",
) -> Tuple[nn.Module, int, int]:
    """
    Fine-tune a BERT model with a wall-clock time budget.

    Returns: (model, epochs_completed, steps_completed)
    """
    model = model.to(device)
    loader = _make_dataloader(
        train_input_ids, train_attention_mask, train_labels,
        batch_size=batch_size, shuffle=True,
    )

    total_steps = len(loader) * max_epochs
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(warmup_ratio * total_steps),
        num_training_steps=total_steps,
    )

    start = time.time()
    epochs_done = 0
    steps_done = 0

    for epoch in range(max_epochs):
        model.train()
        for batch in loader:
            input_ids, attn_mask, labels = [b.to(device) for b in batch]
            outputs = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            steps_done += 1

            if (time.time() - start) >= max_seconds:
                return model, epochs_done, steps_done

        epochs_done += 1
        if (time.time() - start) >= max_seconds:
            break

    return model, epochs_done, steps_done


# ── Prediction ───────────────────────────────────────────────────────────────

def predict_ner(
    model: nn.Module,
    input_ids: np.ndarray,
    attention_mask: np.ndarray,
    labels: np.ndarray,
    batch_size: int = 32,
    device: str = "cpu",
) -> Tuple[list, list]:
    """
    Predict NER tags. Returns (y_true_entities, y_pred_entities) as lists of
    lists of tag strings, filtering out padding (-100) tokens.
    """
    model = model.to(device)
    model.eval()
    loader = _make_dataloader(input_ids, attention_mask, labels, batch_size, shuffle=False)

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in loader:
            b_input_ids, b_attn_mask, b_labels = [b.to(device) for b in batch]
            outputs = model(input_ids=b_input_ids, attention_mask=b_attn_mask)
            logits = outputs.logits  # (batch, seq_len, num_labels)
            preds = torch.argmax(logits, dim=-1).cpu().numpy()
            labels_np = b_labels.cpu().numpy()

            for pred_seq, label_seq in zip(preds, labels_np):
                pred_tags = []
                true_tags = []
                for p, l in zip(pred_seq, label_seq):
                    if l == -100:
                        continue
                    pred_tags.append(p)
                    true_tags.append(l)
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
    """Predict class labels for sequence classification."""
    model = model.to(device)
    model.eval()
    ds = TensorDataset(
        torch.tensor(input_ids, dtype=torch.long),
        torch.tensor(attention_mask, dtype=torch.long),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

    all_preds = []
    with torch.no_grad():
        for batch in loader:
            b_input_ids, b_attn_mask = [b.to(device) for b in batch]
            outputs = model(input_ids=b_input_ids, attention_mask=b_attn_mask)
            preds = torch.argmax(outputs.logits, dim=-1).cpu().numpy()
            all_preds.append(preds)

    return np.concatenate(all_preds)
