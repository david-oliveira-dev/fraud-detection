# Fraud Detection & Anomaly Detection

Sistema **ponta a ponta** de **detecção de fraude e anomalia** em transações
financeiras: de dados a score servido em API, com dashboard de monitoramento,
comparação de detectores não supervisionados + supervisionado, camada de alertas
acionáveis, tracking de experimentos e containerização. Projeto de portfólio para
**Cientista de Dados Pleno**, com foco em rigor de dados desbalanceados (PR-AUC,
sem vazamento temporal) e em decisão de negócio (o que fazer com cada alerta).

![CI](https://github.com/david-oliveira-dev/fraud-detection/actions/workflows/ci.yml/badge.svg)

> ⚠️ **Sobre os dados.** Este projeto roda sobre **dados sintéticos**, gerados por
> [`src/data/generate_synthetic.py`](src/data/generate_synthetic.py). A escolha é
> deliberada: o objetivo aqui é a **engenharia ponta a ponta** — pipeline, avaliação
> sem vazamento temporal, serviço, camada de alertas e monitoramento — e não a
> descoberta de um sinal novo. Como o gerador planta os padrões que os modelos
> recuperam, **as métricas abaixo não são comparáveis a benchmarks de dado real**
> (o ROC-AUC de 1.000 do XGBoost é justamente esse efeito). Leia-as como validação
> de que o pipeline funciona de ponta a ponta, não como desempenho esperado em
> produção.

## Contexto de negócio
Fraude em pagamentos é um problema de **classe rara e cara**: menos de 1% das
transações é fraude, mas cada uma não capturada vira perda direta — e cada alerta
falso gera atrito com o cliente e custo de revisão manual. O desafio não é
"acertar 99%" (aprovar tudo já acerta 99,4%), e sim **maximizar a captura de
fraude sem afogar a operação em falsos positivos**. Esta plataforma pontua cada
transação em tempo real, classifica a severidade e recomenda uma ação
(aprovar / revisar / segurar / bloquear). Público-alvo: finanças e e-commerce.

## Stack
Python 3.12 · Pandas/NumPy · scikit-learn (Isolation Forest, LOF, One-Class SVM) ·
TensorFlow-CPU (Autoencoder) · XGBoost · MLflow · FastAPI · Streamlit · Plotly ·
SQLAlchemy/PostgreSQL · Docker · pytest

## Arquitetura
```
 generate_synthetic ─▶ ETL ─▶ PostgreSQL / parquet
   (transações +        │              │
    fraude rotulada)    ▼              ▼
          Feature Engineering ─▶ Split temporal (treino no passado, teste no futuro)
          (hora cíclica, log,      │  Isolation Forest · LOF · One-Class SVM
           flags de risco,         │  · Autoencoder · XGBoost
           one-hot categoria)      │      └─▶ MLflow (PR-AUC/ROC/recall/precisão/F1)
                                   ▼
                       melhor modelo por PR-AUC (re-treinado + calibrado 0–1)
                                   │
                ┌──────────────────┴───────────────────┐
                ▼                                        ▼
          API FastAPI  ◀── /predict ──  Dashboard Streamlit + Camada de alertas
     (/health /predict /batch)          (monitoramento + simulador)
```
Detalhes, fluxograma de decisão e trade-offs em
[`reports/ARCHITECTURE.md`](reports/ARCHITECTURE.md).

## Resultados

Dataset sintético desbalanceado: **60.000 transações, 0,60% de fraude**. Avaliação
em **holdout temporal** (últimos 20 dias como teste — treino sempre anterior ao
teste, sem vazamento de futuro). Métrica principal: **PR-AUC** (average precision),
a mais honesta sob forte desbalanceamento.

![Comparação entre os detectores](reports/figures/comparacao_detectores.png)

![Curva precisão–recall e distribuição de scores](reports/figures/curva_pr_e_scores.png)

> Os dois gráficos acima **tornam visível a limitação declarada no topo**: a curva
> precisão–recall encosta no canto ideal e a distribuição de scores separa as
> classes quase sem sobreposição. Em dado real de fraude isso **não acontece** —
> as distribuições se cruzam, e é nessa faixa de sobreposição que mora a decisão
> difícil. Aqui o gerador plantou os padrões que os modelos recuperam. O valor do
> projeto está no pipeline e nas escolhas de avaliação, não neste número.

| Modelo | PR-AUC | ROC-AUC | Recall | Precisão | F1 |
|---|---|---|---|---|---|
| **XGBoost** ✅ | **0.996** | 1.000 | 0.921 | 1.000 | **0.959** |
| One-Class SVM | 0.925 | 0.999 | 0.908 | 0.812 | 0.857 |
| Isolation Forest | 0.842 | 0.993 | 0.816 | 0.912 | 0.861 |
| Autoencoder | 0.778 | 0.985 | 0.632 | 0.828 | 0.716 |
| LOF | 0.260 | 0.776 | 0.263 | 0.377 | 0.310 |

**XGBoost** venceu com folga (PR-AUC ~0,996): com rótulos disponíveis, o boosting
combina os indícios (valor, hora, distância, país, idade da conta) melhor que
qualquer detector não supervisionado — captura **92% das fraudes com 100% de
precisão** no limiar de melhor F1. Entre os **não supervisionados** (que operam
*sem rótulo*), o **One-Class SVM** liderou, seguido do **Isolation Forest**; ambos
são úteis para pegar fraudes de padrão novo, sem exemplos rotulados. O **LOF**
generalizou mal para dados novos neste cenário. O vencedor é re-treinado em todo o
histórico, calibrado para score 0–1 e salvo para servir na API.

## Detectores comparados
- **Isolation Forest** — isola anomalias com cortes aleatórios; rápido e robusto.
- **LOF** — outlier por densidade local (`novelty=True` para pontuar dados novos).
- **One-Class SVM** — fronteira em torno do normal; treinado só em legítimas.
- **Autoencoder** — anomalia por erro de reconstrução (treinado só no normal).
- **XGBoost** — classificador supervisionado com `scale_pos_weight` p/ o desbalanceamento.

## Como executar

### Local (venv)
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m src.data.generate_synthetic     # 1) gera transações sintéticas
python -m src.data.etl                     # 2) limpa + split temporal
python -m src.models.train                 # 3) treina, compara e salva o vencedor

uvicorn app.main:app --reload              # API em http://localhost:8000/docs
streamlit run app/dashboard.py             # dashboard em http://localhost:8501
pytest -q                                  # testes
```

### Docker
```bash
docker compose up --build    # sobe Postgres + API (8000) + dashboard (8501)
```
> Treine o modelo antes (`python -m src.models.train`) para gerar `models/model.joblib`.

## Exemplo de uso da API
```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "transaction_id": 1001, "amount": 950.0, "hour": 3, "category": "online",
  "card_present": 0, "foreign": 1, "distance_km": 400.0,
  "account_age_days": 8, "n_tx_24h": 11
}'
# → {"score": 0.98, "severity": "CRITICAL", "action": "Bloquear a transação...", "is_alert": true, "model": "XGBoost"}
```

## Estrutura
```
src/
  data/       generate_synthetic.py · etl.py
  features/   build_features.py
  models/     isolation_forest · lof · ocsvm · autoencoder · xgb · metrics · train · registry · service
  alerts/     alerting.py
app/          main.py (FastAPI) · dashboard.py (Streamlit)
tests/        7 arquivos de teste (dados, ETL, features, métricas, modelos, alertas, API)
reports/      ARCHITECTURE.md · metrics.json
```

## Decisões e melhorias futuras
Ver [`reports/ARCHITECTURE.md`](reports/ARCHITECTURE.md) — inclui por que PR-AUC,
por que split temporal, o trade-off do One-Class SVM e um roteiro de evolução
(features de velocidade em streaming, ensemble de scores, detecção de drift,
explicabilidade por SHAP e feedback loop das revisões manuais).

---
Projeto **04** do portfólio de Data Science Pleno. Anteriores: Customer Churn MLOps,
Credit Risk Scoring, Sales Demand Forecasting.
