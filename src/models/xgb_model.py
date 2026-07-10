"""XGBoost — classificador **supervisionado** de fraude.

Quando existem rótulos, um gradient boosting costuma ser o melhor detector: ele
combina os fracos indícios (valor, hora, distância, categoria...) de forma não
linear. Tratamos o desbalanceamento com `scale_pos_weight` (razão negativos/
positivos), que dá mais peso à classe de fraude sem precisar reamostrar.
"""
from __future__ import annotations

import numpy as np
from xgboost import XGBClassifier


class XGBFraudModel:
    name = "XGBoost"

    def __init__(self, n_estimators: int = 300, max_depth: int = 5, learning_rate: float = 0.1, seed: int = 42):
        self.params = dict(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="aucpr",
            random_state=seed,
            n_jobs=-1,
        )
        self.model: XGBClassifier | None = None

    def fit(self, X, y) -> "XGBFraudModel":
        y = np.asarray(y, int)
        n_pos = max(1, int(y.sum()))
        n_neg = int((y == 0).sum())
        scale = n_neg / n_pos               # compensa o desbalanceamento
        self.model = XGBClassifier(scale_pos_weight=scale, **self.params)
        self.model.fit(np.asarray(X, float), y)
        return self

    def fraud_score(self, X) -> np.ndarray:
        """Probabilidade de fraude (classe 1)."""
        return self.model.predict_proba(np.asarray(X, float))[:, 1]
