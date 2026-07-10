"""Testes da camada de alertas."""
from __future__ import annotations

from src.alerts.alerting import classify, emit


def test_below_threshold_approves():
    alert = classify(score=0.10, decision_threshold=0.30)
    assert alert.severity == "APPROVE"
    assert alert.is_alert is False


def test_review_band():
    alert = classify(score=0.50, decision_threshold=0.30)
    assert alert.severity == "REVIEW"
    assert alert.is_alert is True


def test_high_band():
    alert = classify(score=0.85, decision_threshold=0.30)
    assert alert.severity == "HIGH"


def test_critical_band():
    alert = classify(score=0.97, decision_threshold=0.30)
    assert alert.severity == "CRITICAL"
    assert "Bloquear" in alert.action


def test_emit_returns_serializable_dict():
    result = emit(classify(score=0.97, decision_threshold=0.30))
    assert isinstance(result, dict)
    assert result["severity"] == "CRITICAL"
    assert set(result) >= {"score", "severity", "action", "is_alert"}
