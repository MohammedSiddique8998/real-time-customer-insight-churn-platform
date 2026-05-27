from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class CustomerSignals:
    support_tickets_30d: int
    sentiment_score: float
    product_usage_score: float
    days_since_last_login: int
    tenure_months: int
    monthly_spend: float
    nps_score: int


def sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-value))


def churn_risk_score(signals: CustomerSignals) -> float:
    """Return a 0-100 churn risk score from customer behaviour signals."""
    raw = -0.55
    raw += 0.33 * signals.support_tickets_30d
    raw += 0.055 * signals.days_since_last_login
    raw += -2.2 * signals.sentiment_score
    raw += -1.7 * signals.product_usage_score
    raw += -0.09 * signals.nps_score
    raw += -0.018 * min(signals.tenure_months, 48)
    raw += 0.003 * max(0, 120 - signals.monthly_spend)
    return round(sigmoid(raw) * 100, 2)


def risk_band(score: float) -> str:
    if score >= 70:
        return "High"
    if score >= 40:
        return "Medium"
    return "Low"


def retention_recommendations(row: dict) -> list[str]:
    recommendations = []
    if float(row.get("sentiment_score", 0)) < 0.45:
        recommendations.append("Prioritise a customer-success check-in focused on recent negative sentiment.")
    if int(row.get("support_tickets_30d", 0)) >= 4:
        recommendations.append("Review support history and assign a named owner for unresolved issues.")
    if float(row.get("product_usage_score", 0)) < 0.45:
        recommendations.append("Offer a guided onboarding session to rebuild product engagement.")
    if int(row.get("days_since_last_login", 0)) >= 21:
        recommendations.append("Trigger a reactivation campaign with relevant usage tips.")
    if int(row.get("nps_score", 10)) <= 6:
        recommendations.append("Ask for structured feedback and close the loop with a visible action plan.")
    if not recommendations:
        recommendations.append("Maintain regular value-led communication and monitor engagement signals.")
    return recommendations[:3]
