"""Tests for NLP-specific TIMEGATE modules."""

import numpy as np
import pytest

# ── Test noise injection ─────────────────────────────────────────────────────

def test_inject_label_noise_cls():
    from core.datasets_nlp import inject_label_noise
    labels = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
    rng = np.random.default_rng(42)
    noisy = inject_label_noise(labels, flip_rate=0.5, rng=rng, task="classification")
    # Some should be flipped
    assert noisy.shape == labels.shape
    assert not np.array_equal(noisy, labels), "Expected some flips at 50% rate"


def test_inject_label_noise_ner():
    from core.datasets_nlp import inject_label_noise
    labels = np.array([[0, 1, 2, -100], [3, 4, 0, -100]])
    rng = np.random.default_rng(42)
    noisy = inject_label_noise(labels, flip_rate=0.5, rng=rng, task="ner")
    # Padding tokens (-100) should remain unchanged
    assert noisy[0, 3] == -100
    assert noisy[1, 3] == -100


# ── Test NER metrics ─────────────────────────────────────────────────────────

def test_ner_entity_f1():
    pytest.importorskip("seqeval")
    from core.metrics_nlp import compute_ner_metrics
    label_list = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG",
                  "B-LOC", "I-LOC", "B-MISC", "I-MISC"]
    y_true = [[0, 1, 2, 0, 3, 4]]  # O B-PER I-PER O B-ORG I-ORG
    y_pred = [[0, 1, 2, 0, 3, 4]]  # perfect match
    metrics = compute_ner_metrics(y_true, y_pred, label_list)
    assert metrics["entity_f1"] == 1.0


def test_ner_entity_f1_partial():
    pytest.importorskip("seqeval")
    from core.metrics_nlp import compute_ner_metrics
    label_list = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG",
                  "B-LOC", "I-LOC", "B-MISC", "I-MISC"]
    y_true = [[0, 1, 2, 0]]  # O B-PER I-PER O
    y_pred = [[0, 0, 0, 0]]  # all O (misses entity)
    metrics = compute_ner_metrics(y_true, y_pred, label_list)
    assert metrics["entity_f1"] < 1.0


# ── Test classification metrics ──────────────────────────────────────────────

def test_cls_metrics():
    from core.metrics_nlp import compute_cls_metrics
    y_true = np.array([0, 1, 1, 0, 1])
    y_pred = np.array([0, 1, 0, 0, 1])
    metrics = compute_cls_metrics(y_true, y_pred, ["accuracy"])
    assert metrics["accuracy"] == 0.8


# ── Test scope functions with NLP calibration ────────────────────────────────

def test_ner_label_capacity():
    from core.scope import ScopeCalib, label_capacity
    calib = ScopeCalib(labels_per_hour=120)  # NER rate
    cap = label_capacity(0.5, calib)  # 0.5 hours
    assert cap == 60  # 120 * 0.5


def test_cls_label_capacity():
    from core.scope import ScopeCalib, label_capacity
    calib = ScopeCalib(labels_per_hour=1200)  # Classification rate
    cap = label_capacity(0.2, calib)
    assert cap == 240  # 1200 * 0.2


# ── Test gate integration with NER metrics ───────────────────────────────────

def test_gate_with_ner_metrics():
    from core.gates import absolute_gate, metric_availability
    metrics = {"entity_f1": 0.65}
    assert absolute_gate(metrics, {"entity_f1": 0.50}) is True
    assert absolute_gate(metrics, {"entity_f1": 0.70}) is False

    # M signal
    decisions = [True, True, True]
    assert metric_availability(decisions) == 1
    decisions = [False, True, True]
    assert metric_availability(decisions) == 0
