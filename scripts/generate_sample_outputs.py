import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from risk_engine import retention_recommendations


def read_rows(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_enriched(rows: list[dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) + ["recommended_actions"]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            enriched = dict(row)
            enriched["recommended_actions"] = " | ".join(retention_recommendations(row))
            writer.writerow(enriched)


def main() -> None:
    rows = read_rows(Path("data/sample_customer_interactions.csv"))
    risk_counts = Counter(row["risk_band"] for row in rows)
    churned = sum(int(row["churned"]) for row in rows)
    high_risk_revenue = sum(float(row["monthly_spend"]) for row in rows if row["risk_band"] == "High")
    average_risk = sum(float(row["risk_score"]) for row in rows) / len(rows)
    by_plan = Counter(row["plan"] for row in rows)
    metrics = {
        "customers": len(rows),
        "average_risk_score": round(average_risk, 2),
        "labelled_churn_rate": round(churned / len(rows), 3),
        "risk_band_counts": dict(sorted(risk_counts.items())),
        "customers_by_plan": dict(sorted(by_plan.items())),
        "estimated_monthly_revenue_at_risk": round(high_risk_revenue, 2),
        "note": "Metrics are calculated from the synthetic demo dataset included in this repository.",
    }
    output_dir = Path("results")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "sample_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_enriched(rows, output_dir / "enriched_customer_risk_sample.csv")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
