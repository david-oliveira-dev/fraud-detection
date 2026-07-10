"""Testes de integração da API FastAPI (com um modelo treinado de verdade)."""
from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from src.features.build_features import FeatureBuilder
from src.models.metrics import best_f1_threshold
from src.models.registry import save_bundle
from src.models.xgb_model import XGBFraudModel


@pytest.fixture(scope="module", autouse=True)
def trained_bundle(transactions):
    """Treina um XGBoost pequeno e salva o bundle no caminho padrão.

    Recarrega o singleton do serviço para pegar o modelo recém-salvo.
    """
    builder = FeatureBuilder().fit(transactions)
    X = builder.transform(transactions)
    y = transactions["is_fraud"].to_numpy()
    model = XGBFraudModel(n_estimators=120).fit(X, y)
    scores = model.fraud_score(X)
    thr = best_f1_threshold(y, scores)
    cal = {"score_min": float(scores.min()), "score_max": float(scores.max())}
    save_bundle(model, builder, thr, {"model": model.name}, calibration=cal)

    from src.models import service
    service.get_service.cache_clear()
    yield
    service.get_service.cache_clear()


@pytest.fixture()
def client():
    return TestClient(app)


def test_health_reports_loaded_model(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model"] == "XGBoost"


def test_predict_returns_score_and_severity(client):
    tx = {
        "transaction_id": 1, "amount": 20.0, "hour": 14, "category": "grocery",
        "card_present": 1, "foreign": 0, "distance_km": 3.0,
        "account_age_days": 1200, "n_tx_24h": 2,
    }
    r = client.post("/predict", json=tx)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["score"] <= 1.0
    assert body["severity"] in {"APPROVE", "REVIEW", "HIGH", "CRITICAL"}
    assert body["model"] == "XGBoost"


def test_fraud_like_scores_higher_than_legit_like(client):
    legit = {
        "amount": 18.0, "hour": 13, "category": "grocery", "card_present": 1,
        "foreign": 0, "distance_km": 2.0, "account_age_days": 1500, "n_tx_24h": 2,
    }
    fraud = {
        "amount": 950.0, "hour": 3, "category": "online", "card_present": 0,
        "foreign": 1, "distance_km": 400.0, "account_age_days": 8, "n_tx_24h": 11,
    }
    s_legit = client.post("/predict", json=legit).json()["score"]
    s_fraud = client.post("/predict", json=fraud).json()["score"]
    assert s_fraud > s_legit


def test_invalid_hour_is_rejected(client):
    bad = {
        "amount": 10.0, "hour": 99, "category": "online", "card_present": 0,
        "foreign": 0, "distance_km": 1.0, "account_age_days": 100, "n_tx_24h": 1,
    }
    assert client.post("/predict", json=bad).status_code == 422


def test_batch_endpoint(client):
    txs = [
        {"amount": 10.0, "hour": 12, "category": "gas", "card_present": 1,
         "foreign": 0, "distance_km": 1.0, "account_age_days": 900, "n_tx_24h": 1},
        {"amount": 800.0, "hour": 2, "category": "travel", "card_present": 0,
         "foreign": 1, "distance_km": 300.0, "account_age_days": 5, "n_tx_24h": 10},
    ]
    r = client.post("/predict/batch", json=txs)
    assert r.status_code == 200
    assert len(r.json()) == 2
    assert all(np.isfinite(p["score"]) for p in r.json())
