"""Treina e compara todos os detectores; registra no MLflow e salva o vencedor.

Fluxo:
1. carrega treino/teste (roda o ETL se necessário);
2. constrói features com o `FeatureBuilder` (fit no treino, transform no teste);
3. treina os 5 modelos — 4 não supervisionados (Isolation Forest, LOF, One-Class
   SVM, Autoencoder) e 1 supervisionado (XGBoost);
4. avalia no teste com métricas de fraude (PR-AUC como critério principal);
5. loga parâmetros/métricas no MLflow (best-effort);
6. elege o melhor por PR-AUC, re-treina em todo o histórico e salva o bundle.

Uso:
    python -m src.models.train
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from src.data.etl import PROCESSED_DIR, run_etl
from src.features.build_features import FeatureBuilder
from src.models.autoencoder_model import AutoencoderDetector
from src.models.isolation_forest_model import IsolationForestDetector
from src.models.lof_model import LOFDetector
from src.models.metrics import all_metrics, best_f1_threshold
from src.models.ocsvm_model import OneClassSVMDetector
from src.models.registry import save_bundle
from src.models.xgb_model import XGBFraudModel

REPORTS_DIR = Path(__file__).resolve().parents[2] / "models"
METRICS_PATH = Path(__file__).resolve().parents[2] / "reports" / "metrics.json"


class Detector(Protocol):
    name: str
    def fit(self, X, y=None): ...
    def fraud_score(self, X) -> np.ndarray: ...


def _load_splits() -> tuple[pd.DataFrame, pd.DataFrame]:
    train_p, test_p = PROCESSED_DIR / "train.parquet", PROCESSED_DIR / "test.parquet"
    if train_p.exists() and test_p.exists():
        return pd.read_parquet(train_p), pd.read_parquet(test_p)
    return run_etl()


def _build_models() -> list[Detector]:
    return [
        IsolationForestDetector(),
        LOFDetector(),
        OneClassSVMDetector(),
        AutoencoderDetector(),
        XGBFraudModel(),
    ]


def train_and_compare(train: pd.DataFrame, test: pd.DataFrame) -> tuple[list[dict], Detector, FeatureBuilder]:
    """Treina todos os modelos e devolve (placar, melhor_detector, builder)."""
    builder = FeatureBuilder().fit(train)
    X_train, y_train = builder.transform(train), train["is_fraud"].to_numpy()
    X_test, y_test = builder.transform(test), test["is_fraud"].to_numpy()

    try:
        import mlflow as mlflow_mod
        mlflow_mod.set_experiment("fraud-detection")
        mlflow = mlflow_mod
    except Exception:
        mlflow = None

    leaderboard, fitted = [], {}
    for model in _build_models():
        model.fit(X_train, y_train)
        # Limiar calibrado no treino, aplicado no teste (sem espiar o teste).
        thr = best_f1_threshold(y_train, model.fraud_score(X_train))
        scores_test = model.fraud_score(X_test)
        m = all_metrics(y_test, scores_test, threshold=thr)
        m["model"] = model.name
        leaderboard.append(m)
        fitted[model.name] = model

        if mlflow is not None:
            with mlflow.start_run(run_name=model.name):
                mlflow.log_params({"model": model.name})
                mlflow.log_metrics({k: v for k, v in m.items() if isinstance(v, (int, float))})

    # Critério de negócio: melhor PR-AUC (desempate por recall).
    leaderboard.sort(key=lambda r: (r["pr_auc"], r["recall"]), reverse=True)
    best_name = leaderboard[0]["model"]
    return leaderboard, fitted[best_name], builder


def main() -> None:
    train, test = _load_splits()
    leaderboard, best, builder = train_and_compare(train, test)

    best_row = leaderboard[0]
    print("\n=== Placar (ordenado por PR-AUC) ===")
    for r in leaderboard:
        print(f"{r['model']:>15}  PR-AUC={r['pr_auc']:.4f}  ROC-AUC={r['roc_auc']:.4f}  "
              f"recall={r['recall']:.3f}  precision={r['precision']:.3f}  F1={r['f1']:.3f}")
    print(f"\nMelhor modelo: {best_row['model']} (PR-AUC={best_row['pr_auc']:.4f})")

    # Re-treina o vencedor em treino+teste (todo o histórico) para servir.
    full = pd.concat([train, test], ignore_index=True)
    builder = FeatureBuilder().fit(full)
    X_full, y_full = builder.transform(full), full["is_fraud"].to_numpy()
    best.fit(X_full, y_full)
    full_scores = best.fraud_score(X_full)
    thr = best_f1_threshold(y_full, full_scores)
    calibration = {"score_min": float(full_scores.min()), "score_max": float(full_scores.max())}

    save_bundle(best, builder, thr, best_row, calibration=calibration)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(leaderboard, indent=2, ensure_ascii=False))
    (REPORTS_DIR / "best_model.json").write_text(
        json.dumps({"model": best_row["model"], **best_row}, indent=2, ensure_ascii=False)
    )
    print(f"Bundle salvo. Métricas em {METRICS_PATH}")


if __name__ == "__main__":
    main()
