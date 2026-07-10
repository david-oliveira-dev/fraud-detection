"""Camada de alertas: transforma o score do modelo em ação operacional.

Um bom detector não basta — a equipe antifraude precisa saber **o que fazer**. Aqui
mapeamos o score de fraude em níveis de severidade com ações recomendadas e
emitimos um alerta estruturado (logado; em produção iria para fila/e-mail/Slack).

Faixas (sobre o score normalizado 0–1 do modelo servido):
- score < limiar            → sem alerta (aprova)
- limiar ≤ score < 0.80     → REVIEW  (revisão manual)
- 0.80 ≤ score < 0.95       → HIGH    (segura a transação)
- score ≥ 0.95              → CRITICAL (bloqueia + abre caso)
"""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass

logger = logging.getLogger("fraud.alerts")

# Faixas de severidade sobre o score. O primeiro corte é o limiar do modelo.
HIGH_THRESHOLD = 0.80
CRITICAL_THRESHOLD = 0.95

ACTIONS = {
    "APPROVE": "Aprovar automaticamente.",
    "REVIEW": "Enviar para revisão manual da equipe antifraude.",
    "HIGH": "Segurar a transação e solicitar autenticação adicional.",
    "CRITICAL": "Bloquear a transação e abrir caso de investigação.",
}


@dataclass
class Alert:
    transaction_id: int | None
    score: float
    severity: str
    action: str
    is_alert: bool


def classify(score: float, decision_threshold: float) -> Alert:
    """Classifica um único score em severidade + ação recomendada."""
    score = float(score)
    if score < decision_threshold:
        sev = "APPROVE"
    elif score >= CRITICAL_THRESHOLD:
        sev = "CRITICAL"
    elif score >= HIGH_THRESHOLD:
        sev = "HIGH"
    else:
        sev = "REVIEW"

    return Alert(
        transaction_id=None,
        score=round(score, 4),
        severity=sev,
        action=ACTIONS[sev],
        is_alert=sev != "APPROVE",
    )


def emit(alert: Alert) -> dict:
    """Registra o alerta (best-effort) e devolve o dict serializável."""
    if alert.is_alert:
        logger.warning(
            "ALERTA fraude tx=%s severidade=%s score=%.4f",
            alert.transaction_id, alert.severity, alert.score,
        )
    return asdict(alert)
