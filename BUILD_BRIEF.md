# BUILD_BRIEF — Fraud Detection & Anomaly Detection

Roteiro incremental do projeto. Cada etapa fecha com testes verdes + commit.

## Objetivo
Sistema de detecção de fraude/anomalia pronto para produção, comparando
detectores não supervisionados e um classificador supervisionado, servido por
API e monitorado por dashboard.

## Etapas
1. **Dados sintéticos** — gerador de transações com fraude rotulada, desbalanceado
   (~0,6%), com sinais interpretáveis. → `src/data/generate_synthetic.py`
2. **ETL** — carga, limpeza defensiva e split temporal sem vazamento; persistência
   opcional em PostgreSQL. → `src/data/etl.py`
3. **Feature engineering** — encoding cíclico de hora, log de valores, flags de
   risco, one-hot de categoria; colunas fixadas no fit. → `src/features/build_features.py`
4. **Modelos** — Isolation Forest, LOF, One-Class SVM, Autoencoder, XGBoost, sob
   uma interface comum (`fit`/`fraud_score`). → `src/models/*.py`
5. **Métricas** — PR-AUC, ROC-AUC, recall, precisão, F1 e limiar por F1.
   → `src/models/metrics.py`
6. **Treino & comparação** — treina todos, avalia no teste, loga no MLflow, elege
   o melhor por PR-AUC e salva o bundle. → `src/models/train.py`
7. **Alertas** — score → severidade (APPROVE/REVIEW/HIGH/CRITICAL) + ação.
   → `src/alerts/alerting.py`
8. **Serviço + API** — inferência única + FastAPI (`/health`, `/predict`,
   `/predict/batch`). → `src/models/service.py`, `app/main.py`
9. **Dashboard** — monitoramento + simulador. → `app/dashboard.py`
10. **Empacotamento** — Docker, docker-compose (Postgres + API + dashboard), CI.
11. **Documentação** — README, diagrama de arquitetura, relatório técnico.

## Definição de pronto
- `pytest -q` verde localmente e no CI.
- `python -m src.models.train` gera o bundle e o `reports/metrics.json`.
- API sobe e responde `/health` e `/predict`.
- README com contexto de negócio, arquitetura, resultados e trade-offs.
