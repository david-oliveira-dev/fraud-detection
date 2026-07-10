# Arquitetura — Fraud Detection & Anomaly Detection

## Visão geral

```
 generate_synthetic ─▶ ETL ─▶ PostgreSQL (opcional) / parquet
   (transações +        │                 │
    fraude rotulada)    ▼                 ▼
              Feature Engineering ─▶ Split temporal (treino no passado, teste no futuro)
              (hora cíclica, log de           │
               valor/distância, flags   ┌─────┴──────────────────────────────┐
               de risco, one-hot)        │  Detectores não supervisionados    │  Supervisionado
                                         │  Isolation Forest · LOF · OC-SVM   │  XGBoost
                                         │  · Autoencoder (erro reconstrução) │  (scale_pos_weight)
                                         └─────┬──────────────────────────────┘
                                               │  métricas de fraude (PR-AUC/ROC/recall/precisão/F1)
                                               ▼          └─▶ MLflow (tracking)
                                     melhor modelo por PR-AUC
                                     (re-treinado em todo o histórico + calibração 0–1)
                                               │  bundle: modelo + FeatureBuilder + limiar + calibração
                        ┌──────────────────────┴───────────────────────┐
                        ▼                                                ▼
                 Serviço de inferência                          Camada de alertas
                 (score normalizado 0–1)                 APPROVE · REVIEW · HIGH · CRITICAL
                        │                                                │
             ┌──────────┴───────────┐                                    │
             ▼                      ▼                                     ▼
        API FastAPI          Dashboard Streamlit                    logs / fila
   /health /predict /batch   (monitoramento + simulador)         (e-mail/Slack em prod)
```

## Fluxograma de decisão (inferência)

```
transação ─▶ FeatureBuilder.transform ─▶ detector.fraud_score ─▶ normaliza [0,1]
                                                                      │
                                       score < limiar ───────────────┼──▶ APPROVE (aprova)
                                       limiar ≤ score < 0.80 ─────────┼──▶ REVIEW  (revisão manual)
                                       0.80 ≤ score < 0.95 ───────────┼──▶ HIGH    (segura + 2FA)
                                       score ≥ 0.95 ──────────────────┴──▶ CRITICAL (bloqueia + caso)
```

## Decisões técnicas e trade-offs

- **Por que vários detectores?** Fraude nem sempre tem rótulo. Os não
  supervisionados (Isolation Forest, LOF, One-Class SVM, Autoencoder) funcionam
  sem rótulo e capturam anomalias novas; o XGBoost supervisionado é mais preciso
  quando há rótulos. Comparamos todos sob a mesma régua.
- **Interface única `fraud_score` (maior = mais suspeito)** permite trocar de
  modelo sem tocar na API/alertas. A escala varia por modelo, então normalizamos
  para [0,1] com calibração min–max salva no bundle.
- **PR-AUC como critério** porque, com ~0,6% de fraude, ROC-AUC é otimista e
  acurácia é inútil. Recall e precisão traduzem o trade-off perda evitada × custo
  de revisão.
- **Split temporal** (treino no passado, teste no futuro) reproduz o cenário real
  e evita vazamento que um split aleatório causaria.
- **One-Class SVM subamostrado** (O(n²)) — treina só numa amostra de legítimas,
  mantendo custo tratável e fidelidade ao conceito "one-class".

## Melhorias futuras
- Features de velocidade/agregação por cartão em janela deslizante (streaming).
- Ensemble dos scores (média/stacking) em vez de escolher um único modelo.
- Detecção de *drift* e re-treino automático (o padrão de fraude muda).
- Explicabilidade por transação (SHAP) para justificar cada bloqueio.
- Feedback loop com o resultado das revisões manuais (aprendizado ativo).
```
