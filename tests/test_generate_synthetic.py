"""Testes do gerador de transações sintéticas."""
from __future__ import annotations

from src.data.generate_synthetic import generate_transactions

EXPECTED_COLUMNS = {
    "transaction_id", "timestamp", "amount", "hour", "category",
    "card_present", "foreign", "distance_km", "account_age_days",
    "n_tx_24h", "is_fraud",
}


def test_shape_and_columns():
    df = generate_transactions(n=5000, fraud_rate=0.01, seed=1)
    assert len(df) == 5000
    assert EXPECTED_COLUMNS.issubset(df.columns)


def test_fraud_rate_is_respected():
    df = generate_transactions(n=10000, fraud_rate=0.02, seed=1)
    rate = df["is_fraud"].mean()
    assert 0.015 <= rate <= 0.025          # próximo do alvo


def test_is_deterministic():
    a = generate_transactions(n=2000, seed=7)
    b = generate_transactions(n=2000, seed=7)
    assert a.equals(b)


def test_no_negative_values_and_valid_hours():
    df = generate_transactions(n=3000, seed=3)
    assert (df["amount"] >= 0).all()
    assert (df["distance_km"] >= 0).all()
    assert df["hour"].between(0, 23).all()


def test_fraud_is_more_extreme_than_legit():
    """Sanidade do sinal: fraude tende a valores e distâncias maiores."""
    df = generate_transactions(n=20000, fraud_rate=0.05, seed=5)
    fraud, legit = df[df.is_fraud == 1], df[df.is_fraud == 0]
    assert fraud["amount"].median() > legit["amount"].median()
    assert fraud["distance_km"].median() > legit["distance_km"].median()
