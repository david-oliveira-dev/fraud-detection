"""Testes dos detectores: cada modelo deve separar fraude melhor que o acaso."""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from src.models.autoencoder_model import AutoencoderDetector
from src.models.isolation_forest_model import IsolationForestDetector
from src.models.lof_model import LOFDetector
from src.models.ocsvm_model import OneClassSVMDetector
from src.models.xgb_model import XGBFraudModel


def _auc(model, features) -> float:
    X_train, y_train, X_test, y_test = features
    model.fit(X_train, y_train)
    scores = model.fraud_score(X_test)
    assert scores.shape[0] == len(y_test)
    assert np.isfinite(scores).all()
    return roc_auc_score(y_test, scores)


@pytest.mark.parametrize("factory", [
    IsolationForestDetector,
    LOFDetector,
    OneClassSVMDetector,
])
def test_anomaly_detectors_beat_random(factory, features):
    """Detectores não supervisionados: melhores que o acaso (AUC > 0.5)."""
    assert _auc(factory(), features) > 0.5


def test_xgboost_separates_fraud_well(features):
    """Supervisionado deve ter desempenho forte no dataset sintético."""
    assert _auc(XGBFraudModel(n_estimators=150), features) > 0.85


def test_autoencoder_beats_random(features):
    """Autoencoder (poucas épocas) ainda deve capturar sinal de anomalia."""
    assert _auc(AutoencoderDetector(epochs=8), features) > 0.5


def test_higher_score_means_more_suspicious(features):
    """Score médio das fraudes > score médio das legítimas (XGBoost)."""
    X_train, y_train, X_test, y_test = features
    model = XGBFraudModel(n_estimators=150).fit(X_train, y_train)
    scores = model.fraud_score(X_test)
    assert scores[y_test == 1].mean() > scores[y_test == 0].mean()
