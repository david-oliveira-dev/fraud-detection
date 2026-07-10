"""Gerador de transações financeiras sintéticas com fraude rotulada.

Em vez de ruído aleatório, cada transação é montada a partir de **componentes
interpretáveis** de comportamento de pagamento — valor, hora do dia, categoria do
comerciante, se o cartão estava presente, distância em relação à residência do
cliente e idade da conta. As fraudes são geradas como **desvios plausíveis** desse
comportamento (valores atípicos, madrugada, cartão não presente, país estrangeiro),
para que os detectores de anomalia (Isolation Forest, LOF, One-Class SVM,
Autoencoder) e o classificador supervisionado (XGBoost) tenham sinal real para
aprender e as métricas façam sentido de negócio.

O dataset é **fortemente desbalanceado** (~0,6% de fraude), como no mundo real —
o que torna acurácia inútil e obriga a usar PR-AUC / recall / precisão.

Uso:
    python -m src.data.generate_synthetic --n 60000 --fraud-rate 0.006 --seed 42
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"

# Categorias de comerciante e a probabilidade de uma transação legítima cair em
# cada uma. Algumas categorias (ex.: "online", "travel") concentram mais fraude.
CATEGORIES = ["grocery", "restaurant", "retail", "online", "travel", "gas", "health"]
CATEGORY_PROBS = np.array([0.28, 0.18, 0.20, 0.15, 0.05, 0.09, 0.05])
# Valor médio (log-normal) típico por categoria.
CATEGORY_MEAN_LOG = {
    "grocery": 3.6, "restaurant": 3.4, "retail": 4.0, "online": 4.1,
    "travel": 5.3, "gas": 3.8, "health": 4.4,
}


def _legit_transactions(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Transações legítimas: comportamento 'normal' do titular do cartão."""
    category = rng.choice(CATEGORIES, size=n, p=CATEGORY_PROBS)
    mean_log = np.array([CATEGORY_MEAN_LOG[c] for c in category])
    amount = np.round(rng.lognormal(mean=mean_log, sigma=0.5), 2)

    # Hora do dia: compras concentradas entre 8h e 22h (pico à tarde/noite).
    hour = np.clip(np.round(rng.normal(15, 4, size=n)), 0, 23).astype(int)

    card_present = rng.random(n) < 0.65          # maioria presencial
    foreign = rng.random(n) < 0.03               # poucas no exterior
    distance_km = np.abs(rng.normal(8, 12, size=n)).round(1)  # perto de casa
    account_age_days = rng.integers(90, 3650, size=n)         # contas maduras
    n_tx_24h = rng.poisson(3, size=n)            # ritmo normal de uso

    return pd.DataFrame({
        "amount": amount,
        "hour": hour,
        "category": category,
        "card_present": card_present.astype(int),
        "foreign": foreign.astype(int),
        "distance_km": distance_km,
        "account_age_days": account_age_days,
        "n_tx_24h": n_tx_24h,
        "is_fraud": 0,
    })


def _fraud_transactions(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Fraudes: desvios plausíveis do comportamento normal.

    Nenhum sinal é determinístico — cada característica só *desloca* a
    distribuição, então as classes se sobrepõem (como na vida real) e o modelo
    precisa combinar vários fracos indícios.
    """
    # Fraude tende a categorias online/travel/retail.
    category = rng.choice(CATEGORIES, size=n, p=[0.10, 0.06, 0.22, 0.34, 0.16, 0.06, 0.06])
    mean_log = np.array([CATEGORY_MEAN_LOG[c] for c in category])
    # Valores maiores e mais dispersos (o fraudador "testa o limite").
    amount = np.round(rng.lognormal(mean=mean_log + 0.7, sigma=0.9), 2)

    # Concentra na madrugada (0h-5h) e no fim de tarde.
    hour = np.where(
        rng.random(n) < 0.6,
        rng.integers(0, 6, size=n),
        np.clip(np.round(rng.normal(19, 3, size=n)), 0, 23),
    ).astype(int)

    card_present = rng.random(n) < 0.15          # quase tudo não presencial
    foreign = rng.random(n) < 0.35               # muito mais no exterior
    distance_km = np.abs(rng.normal(120, 90, size=n)).round(1)  # longe de casa
    account_age_days = rng.integers(1, 400, size=n)             # contas novas/tomadas
    n_tx_24h = rng.poisson(9, size=n)            # rajada de transações

    return pd.DataFrame({
        "amount": amount,
        "hour": hour,
        "category": category,
        "card_present": card_present.astype(int),
        "foreign": foreign.astype(int),
        "distance_km": distance_km,
        "account_age_days": account_age_days,
        "n_tx_24h": n_tx_24h,
        "is_fraud": 1,
    })


def generate_transactions(
    n: int = 60000, fraud_rate: float = 0.006, seed: int = 42
) -> pd.DataFrame:
    """Gera um conjunto desbalanceado de transações com rótulo de fraude.

    Retorna DataFrame com colunas de features + `is_fraud` + `transaction_id` +
    `timestamp`, embaralhado cronologicamente ao longo de ~90 dias.
    """
    rng = np.random.default_rng(seed)
    n_fraud = max(1, int(round(n * fraud_rate)))
    n_legit = n - n_fraud

    df = pd.concat(
        [_legit_transactions(n_legit, rng), _fraud_transactions(n_fraud, rng)],
        ignore_index=True,
    )

    # Timestamp: espalha as transações ao longo de 90 dias, respeitando a hora.
    day_offset = rng.integers(0, 90, size=len(df))
    base = pd.Timestamp("2024-01-01")
    df["timestamp"] = (
        base
        + pd.to_timedelta(day_offset, unit="D")
        + pd.to_timedelta(df["hour"], unit="h")
        + pd.to_timedelta(rng.integers(0, 3600, size=len(df)), unit="s")
    )

    df = df.sort_values("timestamp").reset_index(drop=True)
    df.insert(0, "transaction_id", np.arange(1, len(df) + 1))
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=60000, help="nº total de transações")
    parser.add_argument("--fraud-rate", type=float, default=0.006, help="proporção de fraude")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=RAW_DIR / "transactions.parquet")
    args = parser.parse_args()

    df = generate_transactions(args.n, args.fraud_rate, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)

    n_fraud = int(df["is_fraud"].sum())
    print(f"Geradas {len(df):,} transações → {args.out}")
    print(f"Fraudes: {n_fraud:,} ({n_fraud / len(df) * 100:.2f}%)")


if __name__ == "__main__":
    main()
