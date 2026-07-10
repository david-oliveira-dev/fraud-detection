"""Dashboard Streamlit de monitoramento de fraude.

Duas visões:
1. **Monitoramento** — pontua uma amostra de transações e mostra KPIs (volume,
   alertas, distribuição de severidade), a distribuição de scores e as transações
   mais suspeitas.
2. **Simulador** — formulário para pontuar uma transação avulsa em tempo real.

Rode com:
    streamlit run app/dashboard.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.data.generate_synthetic import generate_transactions
from src.models.service import get_service

st.set_page_config(page_title="Fraud Detection", page_icon="🛡️", layout="wide")


@st.cache_resource
def _service():
    return get_service()


@st.cache_data
def _sample(n: int) -> pd.DataFrame:
    processed = Path("data/processed/test.parquet")
    if processed.exists():
        return pd.read_parquet(processed).sample(min(n, 5000), random_state=1)
    return generate_transactions(n=n, seed=7)


st.title("🛡️ Detecção de Fraude — Monitoramento")

try:
    service = _service()
except Exception:
    st.error("Nenhum modelo treinado. Rode `python -m src.models.train` primeiro.")
    st.stop()

st.caption(f"Modelo em produção: **{service.model_name}** · limiar={service.threshold:.3f}")

tab_mon, tab_sim = st.tabs(["📊 Monitoramento", "🧪 Simulador"])

with tab_mon:
    n = st.slider("Transações na amostra", 500, 5000, 2000, step=500)
    df = _sample(n).copy()
    df["score"] = service.score_frame(df)
    df["alerta"] = df["score"] >= service.threshold

    c1, c2, c3 = st.columns(3)
    c1.metric("Transações", f"{len(df):,}")
    c2.metric("Alertas", f"{int(df['alerta'].sum()):,}",
              f"{df['alerta'].mean() * 100:.1f}%")
    if "is_fraud" in df:
        capturadas = int(df.loc[df["alerta"], "is_fraud"].sum())
        total_fraude = int(df["is_fraud"].sum())
        c3.metric("Fraudes capturadas", f"{capturadas}/{total_fraude}")

    st.plotly_chart(
        px.histogram(df, x="score", color="alerta", nbins=50,
                     title="Distribuição dos scores de fraude"),
        use_container_width=True,
    )

    st.subheader("Transações mais suspeitas")
    cols = [c for c in ["transaction_id", "amount", "hour", "category",
                        "foreign", "distance_km", "score"] if c in df]
    st.dataframe(df.sort_values("score", ascending=False)[cols].head(20),
                 use_container_width=True)

with tab_sim:
    st.write("Simule uma transação e veja a decisão do modelo.")
    col1, col2 = st.columns(2)
    with col1:
        amount = st.number_input("Valor (R$)", min_value=0.0, value=250.0)
        hour = st.slider("Hora do dia", 0, 23, 3)
        category = st.selectbox(
            "Categoria", ["grocery", "restaurant", "retail", "online", "travel", "gas", "health"],
            index=3,
        )
        distance_km = st.number_input("Distância de casa (km)", min_value=0.0, value=300.0)
    with col2:
        card_present = st.radio("Cartão presente?", [1, 0], index=1, horizontal=True)
        foreign = st.radio("Exterior?", [0, 1], index=1, horizontal=True)
        account_age_days = st.number_input("Idade da conta (dias)", min_value=0, value=15)
        n_tx_24h = st.number_input("Transações nas últimas 24h", min_value=0, value=9)

    if st.button("Avaliar transação", type="primary"):
        tx = dict(amount=amount, hour=hour, category=category, card_present=card_present,
                  foreign=foreign, distance_km=distance_km, account_age_days=account_age_days,
                  n_tx_24h=n_tx_24h)
        res = service.predict_one(tx)
        color = {"APPROVE": "green", "REVIEW": "orange", "HIGH": "red", "CRITICAL": "red"}
        st.markdown(f"### Score: `{res['score']:.3f}` — "
                    f":{color.get(res['severity'], 'gray')}[{res['severity']}]")
        st.info(res["action"])
