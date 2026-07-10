"""API FastAPI de detecção de fraude em tempo real.

Endpoints:
- `GET  /health`        — verificação de saúde e qual modelo está servindo.
- `POST /predict`       — pontua uma transação e devolve score + severidade + ação.
- `POST /predict/batch` — pontua uma lista de transações.

O modelo é carregado sob demanda (lazy) via `get_service()`; assim a API sobe
mesmo sem modelo treinado e falha com mensagem clara só quando alguém chama
`/predict` sem ter rodado o treino.
"""
from __future__ import annotations

import logging

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO)

app = FastAPI(
    title="Fraud Detection API",
    description="Detecção de fraude/anomalia em transações financeiras.",
    version="1.0.0",
)


class Transaction(BaseModel):
    """Uma transação a ser avaliada (campos = features brutas do modelo)."""

    transaction_id: int | None = Field(default=None, examples=[1001])
    amount: float = Field(..., ge=0, examples=[249.9])
    hour: int = Field(..., ge=0, le=23, examples=[3])
    category: str = Field(..., examples=["online"])
    card_present: int = Field(..., ge=0, le=1, examples=[0])
    foreign: int = Field(..., ge=0, le=1, examples=[1])
    distance_km: float = Field(..., ge=0, examples=[320.5])
    account_age_days: int = Field(..., ge=0, examples=[12])
    n_tx_24h: int = Field(..., ge=0, examples=[9])


class Prediction(BaseModel):
    transaction_id: int | None
    score: float
    severity: str
    action: str
    is_alert: bool
    model: str


@app.get("/health")
def health() -> dict:
    """Saúde do serviço. Informa o modelo servido se já houver um treinado."""
    info: dict[str, object] = {"status": "ok"}
    try:
        from src.models.service import get_service

        info["model"] = get_service().model_name
        info["model_loaded"] = True
    except Exception:
        info["model_loaded"] = False
    return info


def _predict(tx: dict) -> dict:
    from src.models.service import get_service

    try:
        service = get_service()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return service.predict_one(tx)


@app.post("/predict", response_model=Prediction)
def predict(tx: Transaction) -> dict:
    return _predict(tx.model_dump())


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(txs: list[Transaction]) -> list[dict]:
    return [_predict(t.model_dump()) for t in txs]
