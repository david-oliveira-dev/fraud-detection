"""Métricas de avaliação para classificação **desbalanceada** (fraude).

Com ~0,6% de positivos, acurácia é enganosa (prever "tudo legítimo" acerta 99,4%).
Reportamos as métricas que realmente importam em fraude:
- **PR-AUC** (average precision): área sob a curva precisão×recall — a métrica
  principal em detecção de fraude, robusta ao desbalanceamento.
- **ROC-AUC**: capacidade de ordenar fraude acima de legítimo.
- **recall**: fração das fraudes que capturamos (perda evitada).
- **precision**: fração dos alertas que são fraude de verdade (custo operacional).
- **F1**: equilíbrio entre os dois.

Como os detectores devolvem *scores* contínuos, escolhemos o limiar que maximiza
o F1 no conjunto de validação e reportamos precisão/recall/F1 nesse limiar.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Limiar que maximiza o F1 (varre a curva precisão×recall)."""
    prec, rec, thr = precision_recall_curve(y_true, scores)
    # `thr` tem tamanho len(prec)-1; alinhamos ignorando o último ponto.
    f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    if len(thr) == 0:
        return 0.5
    return float(thr[int(np.argmax(f1))])


def all_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float | None = None) -> dict:
    """Devolve o pacote de métricas de fraude a partir de scores contínuos.

    `scores` = probabilidade/score de ser fraude (quanto maior, mais suspeito).
    Se `threshold` não for dado, usa o que maximiza o F1.
    """
    y_true = np.asarray(y_true, int)
    scores = np.asarray(scores, float)

    if threshold is None:
        threshold = best_f1_threshold(y_true, scores)
    y_pred = (scores >= threshold).astype(int)

    # ROC/PR-AUC exigem as duas classes presentes.
    both_classes = len(np.unique(y_true)) == 2
    return {
        "pr_auc": round(float(average_precision_score(y_true, scores)), 4) if both_classes else 0.0,
        "roc_auc": round(float(roc_auc_score(y_true, scores)), 4) if both_classes else 0.0,
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "threshold": round(float(threshold), 6),
    }
