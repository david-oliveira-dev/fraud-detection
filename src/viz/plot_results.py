"""Gera as figuras de resultado usadas no README.

Salva em `reports/figures/`:

- `comparacao_detectores.png` — PR-AUC de cada detector, lido de
  `reports/metrics.json` (não retreina);
- `curva_pr_e_scores.png` — a curva precisão–recall do detector campeão sobre o
  holdout temporal, mais a distribuição de scores por classe. Num problema com
  0,5% de positivos, a curva PR mostra o que a ROC esconde, e a distribuição
  mostra onde o limiar corta.

Uso:
    python -m src.viz.plot_results
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # backend sem display: roda em servidor e no CI
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

from src.models.registry import load_bundle  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("plot_results")

ROOT = Path(__file__).resolve().parents[2]
FIGURAS = ROOT / "reports" / "figures"
METRICS = ROOT / "reports" / "metrics.json"
TEST_PARQUET = ROOT / "data" / "processed" / "test.parquet"


def plot_comparacao_detectores() -> Path:
    """PR-AUC por detector — a métrica de seleção sob forte desbalanceamento."""
    metricas = sorted(json.loads(METRICS.read_text()), key=lambda m: m["pr_auc"])
    nomes = [m["model"] for m in metricas]
    campeao = nomes[-1]

    fig, ax = plt.subplots(figsize=(9, 4))
    cores = ["#c44e52" if n == campeao else "#4c72b0" for n in nomes]
    ax.barh(nomes, [m["pr_auc"] for m in metricas], color=cores)
    for i, m in enumerate(metricas):
        ax.text(m["pr_auc"], i, f"  {m['pr_auc']:.3f}", va="center", fontsize=9)

    ax.set_xlim(0, 1.1)
    ax.set_xlabel("PR-AUC (average precision)")
    ax.set_title("Detectores comparados — supervisionado vs. não supervisionados\n"
                 "PR-AUC é a métrica honesta com 0,6% de fraude")
    fig.tight_layout()

    FIGURAS.mkdir(parents=True, exist_ok=True)
    destino = FIGURAS / "comparacao_detectores.png"
    fig.savefig(destino, dpi=120)
    plt.close(fig)
    logger.info("Salvo %s", destino.name)
    return destino


def plot_curva_pr_e_scores() -> Path:
    """Curva precisão–recall do campeão + distribuição de scores por classe."""
    bundle = load_bundle()
    detector, builder = bundle["detector"], bundle["builder"]
    limiar = bundle["threshold"]

    test = pd.read_parquet(TEST_PARQUET)
    y = test["is_fraud"].to_numpy()
    scores = detector.fraud_score(builder.transform(test))

    precisao, recall, _ = precision_recall_curve(y, scores)
    taxa_base = y.mean()

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))

    ax[0].plot(recall, precisao, color="#c44e52", lw=2, label=bundle["model_name"])
    ax[0].axhline(taxa_base, ls="--", c="k", lw=1,
                  label=f"acaso ({taxa_base:.3%} de fraude)")
    ax[0].set_xlabel("recall (fraudes capturadas)")
    ax[0].set_ylabel("precisão (alertas que eram fraude)")
    ax[0].set_title("Curva precisão–recall no holdout temporal")
    ax[0].set_ylim(-0.02, 1.05)
    ax[0].legend()

    # Distribuição de scores: log no eixo y, senão a classe rara desaparece.
    bins = np.linspace(scores.min(), scores.max(), 60)
    ax[1].hist(scores[y == 0], bins=bins, color="#4c72b0", alpha=0.75, label="legítima")
    ax[1].hist(scores[y == 1], bins=bins, color="#c44e52", alpha=0.85, label="fraude")
    ax[1].axvline(limiar, ls="--", c="k", lw=1, label=f"limiar ({limiar:.3f})")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("score de fraude"); ax[1].set_ylabel("transações (escala log)")
    ax[1].set_title("Separação dos scores e onde o limiar corta")
    ax[1].legend()

    fig.tight_layout()
    FIGURAS.mkdir(parents=True, exist_ok=True)
    destino = FIGURAS / "curva_pr_e_scores.png"
    fig.savefig(destino, dpi=120)
    plt.close(fig)
    logger.info("Salvo %s", destino.name)
    return destino


def main() -> None:
    plot_comparacao_detectores()
    plot_curva_pr_e_scores()


if __name__ == "__main__":
    main()
