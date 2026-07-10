"""Testes da engenharia de features."""
from __future__ import annotations

import numpy as np

from src.features.build_features import FeatureBuilder


def test_transform_is_numeric_and_finite(split):
    train, _ = split
    X = FeatureBuilder().fit_transform(train)
    assert X.shape[0] == len(train)
    assert np.isfinite(X.to_numpy()).all()


def test_columns_are_stable_between_fit_and_transform(split):
    """Teste com categorias faltantes deve manter as mesmas colunas do treino."""
    train, test = split
    builder = FeatureBuilder().fit(train)
    # Subconjunto só com uma categoria — não pode mudar o nº de colunas.
    subset = test[test["category"] == "online"]
    X_sub = builder.transform(subset)
    assert list(X_sub.columns) == builder.columns_


def test_cyclical_hour_encoding():
    """Hora vira seno/cosseno (0h e 23h ficam próximos)."""
    import pandas as pd

    df = pd.DataFrame({
        "amount": [100.0, 100.0], "hour": [0, 23], "category": ["online", "online"],
        "card_present": [1, 1], "foreign": [0, 0], "distance_km": [1.0, 1.0],
        "account_age_days": [100, 100], "n_tx_24h": [1, 1],
    })
    X = FeatureBuilder().fit_transform(df)
    assert {"hour_sin", "hour_cos"}.issubset(X.columns)
    # cos(0) ≈ cos(23h) → codificação cíclica funcionando.
    assert abs(X["hour_cos"].iloc[0] - X["hour_cos"].iloc[1]) < 0.05
