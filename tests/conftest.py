"""Fixtures compartilhadas: dataset sintético pequeno e features prontas."""
from __future__ import annotations

import pytest

from src.data.generate_synthetic import generate_transactions
from src.features.build_features import FeatureBuilder


@pytest.fixture(scope="session")
def transactions():
    """Dataset pequeno mas com fraude suficiente para os testes serem estáveis."""
    return generate_transactions(n=4000, fraud_rate=0.03, seed=42)


@pytest.fixture(scope="session")
def split(transactions):
    """Split 80/20 preservando a ordem temporal."""
    k = int(len(transactions) * 0.8)
    return transactions.iloc[:k].copy(), transactions.iloc[k:].copy()


@pytest.fixture(scope="session")
def features(split):
    """(X_train, y_train, X_test, y_test) já vetorizados."""
    train, test = split
    builder = FeatureBuilder().fit(train)
    return (
        builder.transform(train), train["is_fraud"].to_numpy(),
        builder.transform(test), test["is_fraud"].to_numpy(),
    )
