"""One-Class SVM — fronteira de novidade em torno do comportamento normal.

Aprende uma fronteira que envolve os dados "normais"; pontos fora dela são
anomalias. É poderoso, porém custoso em datasets grandes (O(n²)), então treinamos
apenas com uma **amostra de transações legítimas** — o que também deixa o modelo
mais fiel à ideia de "one-class" (só vê a classe normal).
"""
from __future__ import annotations

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM


class OneClassSVMDetector:
    name = "OneClassSVM"

    def __init__(self, nu: float = 0.02, gamma: str = "scale", max_train: int = 4000, seed: int = 42):
        self.scaler = StandardScaler()
        self.model = OneClassSVM(nu=nu, gamma=gamma, kernel="rbf")
        self.max_train = max_train
        self.seed = seed

    def fit(self, X, y=None) -> "OneClassSVMDetector":
        X = np.asarray(X, float)
        # One-class: treina só com os legítimos, se o rótulo estiver disponível.
        if y is not None:
            X = X[np.asarray(y) == 0]
        # Subamostra para manter o SVM tratável.
        if len(X) > self.max_train:
            rng = np.random.default_rng(self.seed)
            idx = rng.choice(len(X), size=self.max_train, replace=False)
            X = X[idx]
        Xs = self.scaler.fit_transform(X)
        self.model.fit(Xs)
        return self

    def fraud_score(self, X) -> np.ndarray:
        Xs = self.scaler.transform(np.asarray(X, float))
        # decision_function: maior = mais normal → invertemos.
        return -self.model.decision_function(Xs)
