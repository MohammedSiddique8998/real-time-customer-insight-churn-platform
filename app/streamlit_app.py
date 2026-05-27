from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from data_pipeline import load_customer_data, prepare_customer_features, summary_metrics
from modeling import train_churn_model


st.set_page_config(page_title="Customer Insight & Churn Intelligence", layout="wide")
st.title("Real-Time Customer Insight & Churn Intelligence Platform")
st.caption("Interactive customer risk scoring, segmentation and retention recommendation dashboard.")

uploaded = st.sidebar.file_uploader("Upload customer interaction CSV", type=["csv"])
default_path = ROOT / "data" / "sample_customer_interactions.csv"

if uploaded is not None:
    raw_data = pd.read_csv(uploaded)
else:
    raw_data = load_customer_data(default_path)

prepared = prepare_customer_features(raw_data)
metrics = summary_metrics(prepared)

cols = st.columns(4)
cols[0].metric("Customers", f"{metrics['customers']:,}")
cols[1].metric("Average Risk", f"{metrics['average_risk_score']:.1f}")
cols[2].metric("High Risk", f"{metrics['high_risk_customers']:,}")
cols[3].metric("Monthly Revenue at Risk", f"£{metrics['estimated_monthly_revenue_at_risk']:,.0f}")

left, right = st.columns([1.1, 1])
with left:
    st.subheader("Risk Distribution")
    risk_order = ["Low", "Medium", "High"]
    counts = prepared["risk_band"].value_counts().reindex(risk_order, fill_value=0).reset_index()
    counts.columns = ["risk_band", "customers"]
    st.plotly_chart(px.bar(counts, x="risk_band", y="customers", color="risk_band"), use_container_width=True)

with right:
    st.subheader("Segments by Risk and Value")
    st.plotly_chart(
        px.scatter(
            prepared,
            x="product_usage_score",
            y="sentiment_score",
            size="monthly_spend",
            color="risk_band",
            hover_data=["customer_id", "industry", "plan", "recommended_actions"],
        ),
        use_container_width=True,
    )

if "churned" in raw_data.columns:
    st.subheader("Model Evaluation on Synthetic Labels")
    try:
        _, model_metrics = train_churn_model(raw_data)
        st.json(model_metrics)
    except Exception as exc:
        st.warning(f"Model training could not complete: {exc}")

st.subheader("Prioritised Retention Queue")
st.dataframe(
    prepared.sort_values("risk_score", ascending=False)[
        [
            "customer_id",
            "industry",
            "plan",
            "monthly_spend",
            "risk_score",
            "risk_band",
            "recommended_actions",
        ]
    ].head(30),
    use_container_width=True,
)
