"""Engenharia de features para detecção de fraude.

Transforma as colunas brutas em uma matriz numérica pronta para os modelos:
- codifica a hora em componentes cíclicos (seno/cosseno), para 23h e 0h ficarem
  "próximos";
- aplica `log1p` ao valor e à distância (distribuições de cauda longa);
- deriva sinais de negócio (madrugada, valor por idade de conta, categoria de
  risco);
- faz one-hot da categoria do comerciante.

O `FeatureBuilder` guarda as colunas aprendidas no treino e as reaplica no teste
e em produção (mesma ordem, sem vazamento), evitando o clássico bug de "coluna a
mais/a menos" entre treino e inferência.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# Categorias com maior incidência histórica de fraude (usado como flag de risco).
HIGH_RISK_CATEGORIES = {"online", "travel", "retail"}


def _base_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features determinísticas, calculáveis linha a linha (sem estado)."""
    out = pd.DataFrame(index=df.index)

    out["amount_log"] = np.log1p(df["amount"])
    out["distance_log"] = np.log1p(df["distance_km"])
    out["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    out["is_night"] = df["hour"].between(0, 5).astype(int)
    out["card_present"] = df["card_present"].astype(int)
    out["foreign"] = df["foreign"].astype(int)
    out["account_age_days"] = df["account_age_days"].astype(float)
    out["n_tx_24h"] = df["n_tx_24h"].astype(float)

    # Valor relativo à maturidade da conta: contas novas gastando alto é suspeito.
    out["amount_per_account_age"] = df["amount"] / (df["account_age_days"] + 1)
    out["high_risk_category"] = df["category"].isin(HIGH_RISK_CATEGORIES).astype(int)

    # One-hot da categoria (prefixo estável).
    dummies = pd.get_dummies(df["category"], prefix="cat").astype(int)
    return pd.concat([out, dummies], axis=1)


@dataclass
class FeatureBuilder:
    """Constrói features e fixa o conjunto de colunas visto no `fit`."""

    columns_: list[str] = field(default_factory=list)

    def fit(self, df: pd.DataFrame) -> "FeatureBuilder":
        self.columns_ = list(_base_features(df).columns)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        feats = _base_features(df)
        # Reindexa para a ordem/colunas do fit; categorias ausentes viram 0.
        return feats.reindex(columns=self.columns_, fill_value=0)

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)


def build_xy(df: pd.DataFrame, builder: FeatureBuilder | None = None):
    """Atalho: devolve (X, y, builder) a partir de um DataFrame rotulado."""
    builder = builder or FeatureBuilder()
    if not builder.columns_:
        X = builder.fit_transform(df)
    else:
        X = builder.transform(df)
    y = df["is_fraud"].astype(int).to_numpy() if "is_fraud" in df else None
    return X, y, builder
