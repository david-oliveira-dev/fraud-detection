"""Testes do ETL: limpeza e split temporal sem vazamento."""
from __future__ import annotations

import pandas as pd

from src.data.etl import clean, temporal_split


def test_clean_removes_duplicates_and_negatives(transactions):
    df = transactions.copy()
    # Injeta uma duplicata e um valor negativo inválido.
    dup = df.iloc[[0]].copy()
    bad = df.iloc[[1]].copy()
    bad["amount"] = -10
    dirty = pd.concat([df, dup, bad], ignore_index=True)

    cleaned = clean(dirty)
    assert cleaned["transaction_id"].is_unique
    assert (cleaned["amount"] >= 0).all()


def test_temporal_split_has_no_time_leakage(transactions):
    train, test = temporal_split(clean(transactions), test_days=15)
    assert len(train) > 0 and len(test) > 0
    # Todo timestamp de treino é anterior a qualquer timestamp de teste.
    assert train["timestamp"].max() <= test["timestamp"].min()


def test_temporal_split_falls_back_on_small_data():
    """Dataset minúsculo (sem 20 dias) ainda produz treino e teste."""
    df = clean(
        pd.DataFrame({
            "transaction_id": range(10),
            "timestamp": pd.date_range("2024-01-01", periods=10, freq="h"),
            "amount": [10.0] * 10, "hour": [1] * 10, "category": ["online"] * 10,
            "card_present": [0] * 10, "foreign": [0] * 10, "distance_km": [1.0] * 10,
            "account_age_days": [100] * 10, "n_tx_24h": [1] * 10, "is_fraud": [0] * 10,
        })
    )
    train, test = temporal_split(df, test_days=20)
    assert len(train) > 0 and len(test) > 0
