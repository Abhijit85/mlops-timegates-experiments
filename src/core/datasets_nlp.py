"""
NLP dataset loaders for TIMEGATE-NLP experiments.

Supports:
  - CoNLL-2003 NER  (token classification, entity-level F1)
  - SST-2           (sentence classification, accuracy)

Requires: datasets, transformers
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    from datasets import load_dataset, DatasetDict
    from transformers import AutoTokenizer
    HAS_HF = True
except ImportError:
    HAS_HF = False


# ── CoNLL-2003 NER ──────────────────────────────────────────────────────────

NER_LABEL_LIST = [
    "O", "B-PER", "I-PER", "B-ORG", "I-ORG",
    "B-LOC", "I-LOC", "B-MISC", "I-MISC",
]

def _tokenize_and_align_labels(examples, tokenizer, label_all_tokens: bool = True):
    """Tokenize words and realign NER labels to sub-word tokens."""
    tokenized = tokenizer(
        examples["tokens"],
        truncation=True,
        is_split_into_words=True,
        padding="max_length",
        max_length=128,
    )
    all_labels = []
    for i, labels in enumerate(examples["ner_tags"]):
        word_ids = tokenized.word_ids(batch_index=i)
        prev_word_id = None
        label_ids = []
        for word_id in word_ids:
            if word_id is None:
                label_ids.append(-100)
            elif word_id != prev_word_id:
                label_ids.append(labels[word_id])
            else:
                label_ids.append(labels[word_id] if label_all_tokens else -100)
            prev_word_id = word_id
        all_labels.append(label_ids)
    tokenized["labels"] = all_labels
    return tokenized


def load_conll2003(
    tokenizer_name: str = "bert-base-uncased",
    max_length: int = 128,
    cache_dir: Optional[str] = None,
    dataset_cache_dir: Optional[str] = None,
) -> Dict:
    """
    Load and tokenize CoNLL-2003.

    Returns dict with keys:
      - train_input_ids, train_attention_mask, train_labels  (numpy)
      - val_input_ids, val_attention_mask, val_labels        (numpy)
      - label_list
      - tokenizer
    """
    if not HAS_HF:
        raise RuntimeError("Install `datasets` and `transformers` for NLP tasks.")

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, cache_dir=cache_dir)
    ds_cache_dir = dataset_cache_dir if dataset_cache_dir is not None else cache_dir
    dataset = load_dataset("conll2003", cache_dir=ds_cache_dir, trust_remote_code=True)

    tokenized = dataset.map(
        lambda ex: _tokenize_and_align_labels(ex, tokenizer),
        batched=True,
        remove_columns=dataset["train"].column_names,
    )

    def _to_np(split):
        return {
            "input_ids": np.array(split["input_ids"]),
            "attention_mask": np.array(split["attention_mask"]),
            "labels": np.array(split["labels"]),
        }

    train_data = _to_np(tokenized["train"])
    val_data = _to_np(tokenized["validation"])

    return {
        "train_input_ids": train_data["input_ids"],
        "train_attention_mask": train_data["attention_mask"],
        "train_labels": train_data["labels"],
        "val_input_ids": val_data["input_ids"],
        "val_attention_mask": val_data["attention_mask"],
        "val_labels": val_data["labels"],
        "label_list": NER_LABEL_LIST,
        "tokenizer": tokenizer,
        "num_labels": len(NER_LABEL_LIST),
    }


# ── SST-2 Classification ────────────────────────────────────────────────────

def load_sst2(
    tokenizer_name: str = "bert-base-uncased",
    max_length: int = 128,
    cache_dir: Optional[str] = None,
    dataset_cache_dir: Optional[str] = None,
) -> Dict:
    """
    Load and tokenize SST-2.

    Returns dict with keys:
      - train_input_ids, train_attention_mask, train_labels  (numpy)
      - val_input_ids, val_attention_mask, val_labels        (numpy)
      - num_labels
      - tokenizer
    """
    if not HAS_HF:
        raise RuntimeError("Install `datasets` and `transformers` for NLP tasks.")

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, cache_dir=cache_dir)
    ds_cache_dir = dataset_cache_dir if dataset_cache_dir is not None else cache_dir
    dataset = load_dataset("glue", "sst2", cache_dir=ds_cache_dir)

    def _tokenize(examples):
        return tokenizer(
            examples["sentence"],
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )

    tokenized = dataset.map(_tokenize, batched=True)

    def _to_np(split):
        return {
            "input_ids": np.array(split["input_ids"]),
            "attention_mask": np.array(split["attention_mask"]),
            "labels": np.array(split["label"]),
        }

    train_data = _to_np(tokenized["train"])
    val_data = _to_np(tokenized["validation"])

    return {
        "train_input_ids": train_data["input_ids"],
        "train_attention_mask": train_data["attention_mask"],
        "train_labels": train_data["labels"],
        "val_input_ids": val_data["input_ids"],
        "val_attention_mask": val_data["attention_mask"],
        "val_labels": val_data["labels"],
        "num_labels": 2,
        "tokenizer": tokenizer,
    }


# ── Noise injection for labeling simulation ─────────────────────────────────

def inject_label_noise(labels: np.ndarray, flip_rate: float = 0.05,
                       rng: Optional[np.random.Generator] = None,
                       task: str = "classification") -> np.ndarray:
    """
    Inject label noise to simulate annotator variability.

    For NER: randomly flips entity tags (not padding tokens with -100).
    For classification: randomly flips binary labels.
    """
    rng = rng or np.random.default_rng(42)
    noisy = labels.copy()

    if task == "ner":
        # labels shape: (n_samples, seq_len)
        mask = (noisy != -100)
        flip_mask = rng.random(noisy.shape) < flip_rate
        flip_mask = flip_mask & mask
        n_classes = 9  # CoNLL NER tags
        random_labels = rng.integers(0, n_classes, size=noisy.shape)
        noisy[flip_mask] = random_labels[flip_mask]
    else:
        # labels shape: (n_samples,)
        flip_mask = rng.random(len(noisy)) < flip_rate
        noisy[flip_mask] = 1 - noisy[flip_mask]

    return noisy
