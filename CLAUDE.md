# CLAUDE.md — Fraud Detection & Anomaly Detection

Contexto e convenções para qualquer sessão do Claude Code trabalhando neste repo.

## O que é
Projeto de portfólio (Cientista de Dados Pleno): sistema ponta a ponta de
**detecção de fraude e anomalia** em transações financeiras. O roteiro completo
está em **`BUILD_BRIEF.md`** — siga-o etapa a etapa.

## Como trabalhar aqui
- Construção **incremental**: uma etapa do BUILD_BRIEF por vez, com commit ao fim.
- Explique decisões técnicas nos commits e no README (é portfólio).
- **Commits sem a linha `Co-Authored-By`.**
- Não comitar dados grandes, modelos pesados nem segredos. Configs por env var.

## Stack
Python 3.12, Pandas/NumPy, scikit-learn (Isolation Forest, LOF, One-Class SVM),
TensorFlow-CPU (Autoencoder), XGBoost, MLflow, FastAPI, Streamlit, Plotly,
SQLAlchemy + PostgreSQL (opcional), Docker, pytest.

## Ambiente
- Use `venv`; o `pip` global da máquina do dono é bloqueado (PEP 668).
- Máquina **sem GPU** e com HD mecânico: Autoencoder roda em CPU, poucas épocas.
- Testes e CI devem funcionar **sem** PostgreSQL (o ETL ignora o banco se
  `DATABASE_URL` não estiver setado) e com datasets pequenos.

## Regras do domínio (fraude)
- Dataset é **fortemente desbalanceado** (~0,6% fraude): **nunca** use acurácia.
  Métrica principal = **PR-AUC**; reportar também recall/precisão/F1.
- **Sem vazamento temporal**: teste é sempre posterior ao treino; o limiar de
  decisão é calibrado no treino e só aplicado no teste.
- Todo detector expõe a mesma interface: `fit(X, y=None)` e
  `fraud_score(X)` — **maior score = mais suspeito**.
- O score servido é normalizado para [0,1] via calibração salva no bundle, para
  que os alertas funcionem com qualquer modelo vencedor.

## Comandos
```bash
python -m src.data.generate_synthetic   # gera transações sintéticas
python -m src.data.etl                  # limpa + split temporal
python -m src.models.train              # treina, compara, salva o vencedor
uvicorn app.main:app --reload           # API
streamlit run app/dashboard.py          # dashboard
pytest -q                               # testes
```
