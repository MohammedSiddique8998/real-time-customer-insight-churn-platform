import csv
import random
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from risk_engine import CustomerSignals, churn_risk_score, risk_band


INDUSTRIES = ["SaaS", "Retail", "Finance", "Healthcare", "Education", "Logistics"]
PLANS = ["Starter", "Growth", "Enterprise"]


def generate_customer(index: int, rng: random.Random) -> dict:
    plan = rng.choices(PLANS, weights=[0.45, 0.38, 0.17])[0]
    monthly_spend = {
        "Starter": rng.uniform(25, 90),
        "Growth": rng.uniform(95, 220),
        "Enterprise": rng.uniform(240, 650),
    }[plan]
    tenure_months = rng.randint(1, 48)
    support_tickets = max(0, int(rng.gauss(2.0, 1.8)))
    sentiment = min(0.98, max(0.05, rng.gauss(0.66 - support_tickets * 0.045, 0.18)))
    usage = min(0.98, max(0.05, rng.gauss(0.68 - support_tickets * 0.035, 0.20)))
    days_since_login = max(0, int(rng.gauss(9 + support_tickets * 2.8 + (1 - usage) * 18, 8)))
    nps_score = max(0, min(10, int(round(rng.gauss(7.0 + sentiment * 2 - support_tickets * 0.55, 1.8)))))
    risk = churn_risk_score(
        CustomerSignals(
            support_tickets_30d=support_tickets,
            sentiment_score=sentiment,
            product_usage_score=usage,
            days_since_last_login=days_since_login,
            tenure_months=tenure_months,
            monthly_spend=monthly_spend,
            nps_score=nps_score,
        )
    )
    churned = 1 if rng.random() < (risk / 100) else 0
    return {
        "customer_id": f"CUST-{index:04d}",
        "industry": rng.choice(INDUSTRIES),
        "plan": plan,
        "tenure_months": tenure_months,
        "monthly_spend": round(monthly_spend, 2),
        "support_tickets_30d": support_tickets,
        "sentiment_score": round(sentiment, 3),
        "product_usage_score": round(usage, 3),
        "days_since_last_login": days_since_login,
        "nps_score": nps_score,
        "risk_score": risk,
        "risk_band": risk_band(risk),
        "churned": churned,
    }


def main() -> None:
    rng = random.Random(42)
    output = Path("data/sample_customer_interactions.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = [generate_customer(index, rng) for index in range(1, 301)]
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {output}")


if __name__ == "__main__":
    main()
