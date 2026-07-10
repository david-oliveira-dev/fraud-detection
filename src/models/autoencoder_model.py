"""Autoencoder — anomalia por **erro de reconstrução**.

Treinamos uma rede a comprimir e reconstruir apenas transações **legítimas**. Ela
aprende a "cara" do normal; quando recebe uma fraude (fora da distribuição), o
erro de reconstrução (MSE) dispara. Esse erro é o score de fraude.

Mantemos a rede pequena e o treino curto (poucas épocas) — suficiente para o
sinal do dataset sintético e barato de rodar em CPU / CI.
"""
from __future__ import annotations

import os

import numpy as np
from sklearn.preprocessing import StandardScaler

# Silencia logs verbosos do TensorFlow antes de importá-lo.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")


class AutoencoderDetector:
    name = "Autoencoder"

    def __init__(self, epochs: int = 15, batch_size: int = 256, seed: int = 42):
        self.scaler = StandardScaler()
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed
        self.model = None

    def _build(self, n_features: int):
        import tensorflow as tf

        tf.random.set_seed(self.seed)
        layers = tf.keras.layers
        # Gargalo (bottleneck) força a rede a aprender uma representação compacta.
        model = tf.keras.Sequential([
            layers.Input(shape=(n_features,)),
            layers.Dense(32, activation="relu"),
            layers.Dense(16, activation="relu"),
            layers.Dense(8, activation="relu"),      # código latente
            layers.Dense(16, activation="relu"),
            layers.Dense(32, activation="relu"),
            layers.Dense(n_features, activation="linear"),
        ])
        model.compile(optimizer="adam", loss="mse")
        return model

    def fit(self, X, y=None) -> "AutoencoderDetector":
        X = np.asarray(X, float)
        if y is not None:                       # treina só no normal
            X = X[np.asarray(y) == 0]
        Xs = self.scaler.fit_transform(X)
        self.model = self._build(Xs.shape[1])
        self.model.fit(
            Xs, Xs,
            epochs=self.epochs,
            batch_size=self.batch_size,
            shuffle=True,
            verbose=0,
        )
        return self

    def fraud_score(self, X) -> np.ndarray:
        Xs = self.scaler.transform(np.asarray(X, float))
        recon = self.model.predict(Xs, verbose=0)
        # Erro quadrático médio por transação = quão "estranha" ela é.
        return np.mean((Xs - recon) ** 2, axis=1)
