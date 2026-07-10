"""Isolation Forest — detector de anomalia baseado em isolamento.

Ideia: fraudes são raras e "diferentes", então ficam **isoladas** com poucos
cortes aleatórios numa floresta de árvores. O score de anomalia é function do
comprimento médio do caminho até isolar o ponto. Não supervisionado: treina só
com as features (ignora o rótulo), o que é realista quando não há rótulos de
fraude confiáveis.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


class IsolationForestDetector:
    name = "IsolationForest"

    def __init__(self, contamination: float = 0.01, n_estimators: int = 200, seed: int = 42):
        self.scaler = StandardScaler()
        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=seed,
            n_jobs=-1,
        )

    def fit(self, X, y=None) -> "IsolationForestDetector":
        Xs = self.scaler.fit_transform(np.asarray(X, float))
        self.model.fit(Xs)
        return self

    def fraud_score(self, X) -> np.ndarray:
        """Score em que **maior = mais suspeito**.

        `score_samples` do sklearn é o oposto (maior = mais normal), então
        invertemos o sinal.
        """
        Xs = self.scaler.transform(np.asarray(X, float))
        return -self.model.score_samples(Xs)
