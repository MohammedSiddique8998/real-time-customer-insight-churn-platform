from __future__ import annotations

from pathlib import Path

import pandas as pd

from risk_engine import CustomerSignals, churn_risk_score, retention_recommendations, risk_band


REQUIRED_COLUMNS = {
    "customer_id",
    "industry",
    "plan",
    "tenure_months",
    "monthly_spend",
    "support_tickets_30d",
    "sentiment_score",
    "product_usage_score",
    "days_since_last_login",
    "nps_score",
}


def load_customer_data(path: str | Path) -> pd.DataFrame:
    data = pd.read_csv(path)
    missing = REQUIRED_COLUMNS.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    return data


def prepare_customer_features(data: pd.DataFrame) -> pd.DataFrame:
    prepared = data.copy()
    numeric_columns = [
        "tenure_months",
        "monthly_spend",
        "support_tickets_30d",
        "sentiment_score",
        "product_usage_score",
        "days_since_last_login",
        "nps_score",
    ]
    for column in numeric_columns:
        prepared[column] = pd.to_numeric(prepared[column], errors="coerce")
        prepared[column] = prepared[column].fillna(prepared[column].median())

    prepared["risk_score"] = prepared.apply(
        lambda row: churn_risk_score(
            CustomerSignals(
                support_tickets_30d=int(row["support_tickets_30d"]),
                sentiment_score=float(row["sentiment_score"]),
                product_usage_score=float(row["product_usage_score"]),
                days_since_last_login=int(row["days_since_last_login"]),
                tenure_months=int(row["tenure_months"]),
                monthly_spend=float(row["monthly_spend"]),
                nps_score=int(row["nps_score"]),
            )
        ),
        axis=1,
    )
    prepared["risk_band"] = prepared["risk_score"].apply(risk_band)
    prepared["recommended_actions"] = prepared.apply(lambda row: " | ".join(retention_recommendations(row.to_dict())), axis=1)
    prepared["value_segment"] = pd.cut(
        prepared["monthly_spend"],
        bins=[-1, 80, 180, float("inf")],
        labels=["Emerging", "Growth", "Enterprise"],
    )
    return prepared


def summary_metrics(prepared: pd.DataFrame) -> dict:
    return {
        "customers": int(len(prepared)),
        "average_risk_score": round(float(prepared["risk_score"].mean()), 2),
        "high_risk_customers": int((prepared["risk_band"] == "High").sum()),
        "medium_risk_customers": int((prepared["risk_band"] == "Medium").sum()),
        "low_risk_customers": int((prepared["risk_band"] == "Low").sum()),
        "estimated_monthly_revenue_at_risk": round(float(prepared.loc[prepared["risk_band"] == "High", "monthly_spend"].sum()), 2),
    }
