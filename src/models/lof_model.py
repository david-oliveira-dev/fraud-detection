"""Local Outlier Factor (LOF) — anomalia baseada em densidade local.

Compara a densidade de vizinhança de um ponto com a dos seus vizinhos: um ponto
em região muito menos densa que a vizinhança é um outlier. Usamos `novelty=True`
para poder pontuar dados novos (treina no que é considerado "normal" e avalia
transações futuras), o modo adequado a um serviço de fraude online.
"""
from __future__ import annotations

import numpy as np
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler


class LOFDetector:
    name = "LOF"

    def __init__(self, n_neighbors: int = 20, contamination: float = 0.01):
        self.scaler = StandardScaler()
        self.model = LocalOutlierFactor(
            n_neighbors=n_neighbors,
            contamination=contamination,
            novelty=True,
            n_jobs=-1,
        )

    def fit(self, X, y=None) -> "LOFDetector":
        Xs = self.scaler.fit_transform(np.asarray(X, float))
        self.model.fit(Xs)
        return self

    def fraud_score(self, X) -> np.ndarray:
        Xs = self.scaler.transform(np.asarray(X, float))
        # score_samples: maior = mais normal → invertemos.
        return -self.model.score_samples(Xs)
