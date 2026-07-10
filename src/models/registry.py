"""Registro de modelos: salva/carrega o detector vencedor para servir na API.

Serializa um *bundle* com o detector treinado, o `FeatureBuilder` (para reproduzir
exatamente as features em produção), o limiar de decisão e as métricas. O
Autoencoder tem um modelo Keras que não serializa bem via joblib, então ele é
salvo num arquivo `.keras` ao lado (sidecar) e recomposto no carregamento.
"""
from __future__ import annotations

from pathlib import Path

import joblib

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
BUNDLE_PATH = MODELS_DIR / "model.joblib"
KERAS_SIDECAR = MODELS_DIR / "autoencoder.keras"


def save_bundle(
    detector, builder, threshold: float, metrics: dict,
    calibration: dict | None = None, path: Path = BUNDLE_PATH,
) -> Path:
    """Persiste o detector vencedor + artefatos de inferência.

    `calibration` guarda `score_min`/`score_max` para normalizar o score bruto do
    modelo em [0,1] na inferência (necessário porque só o XGBoost já devolve
    probabilidade; os detectores de anomalia têm score em escala arbitrária).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    keras_model = None

    # Extrai o modelo Keras (não-serializável por joblib) para um sidecar.
    if getattr(detector, "name", "") == "Autoencoder" and getattr(detector, "model", None) is not None:
        keras_model = detector.model
        keras_model.save(KERAS_SIDECAR)
        detector.model = None

    bundle = {
        "detector": detector,
        "builder": builder,
        "threshold": float(threshold),
        "metrics": metrics,
        "calibration": calibration or {"score_min": 0.0, "score_max": 1.0},
        "model_name": getattr(detector, "name", "unknown"),
        "has_keras": keras_model is not None,
    }
    joblib.dump(bundle, path)

    if keras_model is not None:          # devolve o modelo ao objeto em memória
        detector.model = keras_model
    return path


def load_bundle(path: Path = BUNDLE_PATH) -> dict:
    """Carrega o bundle e recompõe o modelo Keras, se houver."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} não existe. Treine antes: python -m src.models.train"
        )
    bundle = joblib.load(path)
    if bundle.get("has_keras"):
        import tensorflow as tf

        bundle["detector"].model = tf.keras.models.load_model(KERAS_SIDECAR)
    return bundle
