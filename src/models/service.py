"""Serviço de inferência: carrega o modelo vencedor e pontua transações.

Encapsula tudo o que a API/dashboard precisam: reconstrução das features com o
mesmo `FeatureBuilder` do treino, cálculo do score, normalização para [0,1] via
calibração e classificação do alerta. Carregado uma única vez (o `load_bundle` é
caro) e reaproveitado a cada requisição.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from src.alerts.alerting import classify, emit
from src.models.registry import load_bundle


class FraudService:
    def __init__(self, bundle: dict):
        self.detector = bundle["detector"]
        self.builder = bundle["builder"]
        self.raw_threshold = bundle["threshold"]
        self.model_name = bundle["model_name"]
        cal = bundle.get("calibration", {"score_min": 0.0, "score_max": 1.0})
        self.score_min = cal["score_min"]
        self.score_max = cal["score_max"]
        # Limiar de decisão no espaço normalizado (mesma transformação do score).
        self.threshold = self._normalize(np.array([self.raw_threshold]))[0]

    def _normalize(self, raw: np.ndarray) -> np.ndarray:
        span = self.score_max - self.score_min
        if span <= 0:
            return np.clip(raw, 0.0, 1.0)
        return np.clip((raw - self.score_min) / span, 0.0, 1.0)

    def score_frame(self, df: pd.DataFrame) -> np.ndarray:
        """Score normalizado [0,1] para um DataFrame de transações."""
        X = self.builder.transform(df)
        return self._normalize(self.detector.fraud_score(X))

    def predict_one(self, tx: dict) -> dict:
        """Pontua uma transação (dict) e devolve score + alerta."""
        df = pd.DataFrame([tx])
        score = float(self.score_frame(df)[0])
        alert = classify(score, self.threshold)
        alert.transaction_id = tx.get("transaction_id")
        result = emit(alert)
        result["model"] = self.model_name
        return result


@lru_cache(maxsize=1)
def get_service() -> FraudService:
    """Instância única do serviço (lazy singleton)."""
    return FraudService(load_bundle())
