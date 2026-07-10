"""ETL: carrega as transações brutas, valida, limpa e persiste em camada tratada.

Fluxo: `data/raw/transactions.parquet` → validação/limpeza → split temporal
treino/teste (sem vazamento de futuro) → `data/processed/`. Opcionalmente grava
a tabela tratada num banco PostgreSQL (via `DATABASE_URL`), espelhando o que se
faria em produção; se o banco não estiver disponível, o passo é ignorado sem
quebrar o pipeline.

Uso:
    python -m src.data.etl --test-days 20
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
PROCESSED_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"

REQUIRED_COLUMNS = {
    "transaction_id", "timestamp", "amount", "hour", "category",
    "card_present", "foreign", "distance_km", "account_age_days",
    "n_tx_24h", "is_fraud",
}


def load_raw(path: Path | None = None) -> pd.DataFrame:
    """Lê o parquet bruto e garante o schema mínimo esperado."""
    path = path or RAW_DIR / "transactions.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} não existe. Rode antes: python -m src.data.generate_synthetic"
        )
    df = pd.read_parquet(path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Colunas ausentes no dado bruto: {sorted(missing)}")
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Limpeza defensiva: tipos, duplicatas, valores inválidos."""
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.drop_duplicates(subset="transaction_id")
    # Valores negativos de dinheiro/distância não fazem sentido.
    df = df[(df["amount"] >= 0) & (df["distance_km"] >= 0)]
    df = df.dropna(subset=list(REQUIRED_COLUMNS))
    return df.sort_values("timestamp").reset_index(drop=True)


def temporal_split(df: pd.DataFrame, test_days: int = 20) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Divide treino/teste por corte temporal (os últimos `test_days` viram teste).

    Fraude é um problema *online*: treinar no passado e testar no futuro evita
    o vazamento que um split aleatório causaria.
    """
    cutoff = df["timestamp"].max().normalize() - pd.Timedelta(days=test_days)
    train = df[df["timestamp"] <= cutoff].reset_index(drop=True)
    test = df[df["timestamp"] > cutoff].reset_index(drop=True)
    if train.empty or test.empty:
        # Fallback para datasets pequenos: split 80/20 preservando ordem.
        k = int(len(df) * 0.8)
        train, test = df.iloc[:k].reset_index(drop=True), df.iloc[k:].reset_index(drop=True)
    return train, test


def _maybe_write_db(df: pd.DataFrame, table: str = "transactions") -> bool:
    """Grava no PostgreSQL se `DATABASE_URL` estiver definido e acessível."""
    url = os.getenv("DATABASE_URL")
    if not url:
        return False
    try:
        from sqlalchemy import create_engine

        engine = create_engine(url)
        df.to_sql(table, engine, if_exists="replace", index=False)
        return True
    except Exception as exc:  # banco indisponível não deve quebrar o ETL
        print(f"[ETL] Aviso: não foi possível gravar no banco ({exc}).")
        return False


def run_etl(test_days: int = 20, raw_path: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Executa o ETL completo e materializa treino/teste em parquet."""
    df = clean(load_raw(raw_path))
    train, test = temporal_split(df, test_days=test_days)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train.to_parquet(PROCESSED_DIR / "train.parquet", index=False)
    test.to_parquet(PROCESSED_DIR / "test.parquet", index=False)
    _maybe_write_db(df)
    return train, test


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-days", type=int, default=20)
    args = parser.parse_args()

    train, test = run_etl(test_days=args.test_days)
    print(f"Treino: {len(train):,} linhas ({int(train['is_fraud'].sum())} fraudes)")
    print(f"Teste:  {len(test):,} linhas ({int(test['is_fraud'].sum())} fraudes)")
    print(f"Salvos em {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
