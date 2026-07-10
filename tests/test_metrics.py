"""Testes das métricas de classificação desbalanceada."""
from __future__ import annotations

import numpy as np

from src.models.metrics import all_metrics, best_f1_threshold


def test_perfect_scores_give_auc_one():
    y = np.array([0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.9, 0.95])   # separa perfeitamente
    m = all_metrics(y, scores)
    assert m["pr_auc"] == 1.0
    assert m["roc_auc"] == 1.0
    assert m["recall"] == 1.0


def test_threshold_maximizes_f1():
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.4, 0.6, 0.9])
    thr = best_f1_threshold(y, scores)
    # Um limiar entre 0.4 e 0.6 separa as classes.
    assert 0.4 < thr <= 0.6


def test_single_class_does_not_crash():
    """Se só houver uma classe, AUCs viram 0 em vez de estourar."""
    y = np.zeros(5, dtype=int)
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    m = all_metrics(y, scores)
    assert m["pr_auc"] == 0.0 and m["roc_auc"] == 0.0
