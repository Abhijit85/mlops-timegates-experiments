"""
NLP-specific metrics for TIMEGATE experiments.

- Entity-level F1 for NER (via seqeval)
- Accuracy for sequence classification
"""

from __future__ import annotations

from typing import Dict, List

try:
    from seqeval.metrics import f1_score as seqeval_f1
    from seqeval.metrics import precision_score as seqeval_precision
    from seqeval.metrics import recall_score as seqeval_recall
    HAS_SEQEVAL = True
except ImportError:
    HAS_SEQEVAL = False

from sklearn.metrics import accuracy_score, f1_score


# ── NER entity-level metrics ─────────────────────────────────────────────────

def _ids_to_tags(id_sequences: List[List[int]], label_list: List[str]) -> List[List[str]]:
    """Convert integer label IDs to string tags."""
    result = []
    for seq in id_sequences:
        tags = []
        for idx in seq:
            if 0 <= idx < len(label_list):
                tags.append(label_list[idx])
            else:
                tags.append("O")
        result.append(tags)
    return result


def ner_entity_f1(
    y_true: List[List[int]],
    y_pred: List[List[int]],
    label_list: List[str],
) -> float:
    """Compute entity-level F1 score using seqeval."""
    if not HAS_SEQEVAL:
        raise RuntimeError("Install `seqeval` for NER entity-level metrics.")
    true_tags = _ids_to_tags(y_true, label_list)
    pred_tags = _ids_to_tags(y_pred, label_list)
    return float(seqeval_f1(true_tags, pred_tags))


def ner_entity_precision(
    y_true: List[List[int]],
    y_pred: List[List[int]],
    label_list: List[str],
) -> float:
    if not HAS_SEQEVAL:
        raise RuntimeError("Install `seqeval` for NER entity-level metrics.")
    true_tags = _ids_to_tags(y_true, label_list)
    pred_tags = _ids_to_tags(y_pred, label_list)
    return float(seqeval_precision(true_tags, pred_tags))


def ner_entity_recall(
    y_true: List[List[int]],
    y_pred: List[List[int]],
    label_list: List[str],
) -> float:
    if not HAS_SEQEVAL:
        raise RuntimeError("Install `seqeval` for NER entity-level metrics.")
    true_tags = _ids_to_tags(y_true, label_list)
    pred_tags = _ids_to_tags(y_pred, label_list)
    return float(seqeval_recall(true_tags, pred_tags))


def compute_ner_metrics(
    y_true: List[List[int]],
    y_pred: List[List[int]],
    label_list: List[str],
) -> Dict[str, float]:
    """Compute all NER metrics."""
    return {
        "entity_f1": ner_entity_f1(y_true, y_pred, label_list),
        "entity_precision": ner_entity_precision(y_true, y_pred, label_list),
        "entity_recall": ner_entity_recall(y_true, y_pred, label_list),
    }


# ── Classification metrics ───────────────────────────────────────────────────

def compute_cls_metrics(
    y_true, y_pred, metric_names: List[str],
) -> Dict[str, float]:
    """Compute classification metrics."""
    out = {}
    for name in metric_names:
        if name == "accuracy":
            out[name] = float(accuracy_score(y_true, y_pred))
        elif name == "f1_binary":
            out[name] = float(f1_score(y_true, y_pred, average="binary"))
        elif name == "f1_macro":
            out[name] = float(f1_score(y_true, y_pred, average="macro"))
        else:
            raise ValueError(f"Unknown metric: {name}")
    return out
