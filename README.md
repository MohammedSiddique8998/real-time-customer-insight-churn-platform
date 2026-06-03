# Real-Time Customer Insight & Churn Intelligence Platform

![Customer Insight and Churn Intelligence project banner](assets/readme-hero.png)

Interactive AI analytics project for customer-success teams. The platform turns customer interaction signals into churn-risk scores, value/risk segments and retention recommendations.

## Recruiter-Friendly Summary

This project demonstrates how customer data can be transformed into decision-ready insight for retention teams. It includes a synthetic customer interaction dataset, a reproducible preprocessing pipeline, a churn-risk scoring engine, an optional scikit-learn classifier, and a Streamlit dashboard for exploring customer segments and prioritising retention actions.

## Business Use Case

Customer-success teams often have support tickets, product usage, sentiment, tenure and spend data, but no clear way to prioritise which accounts need attention first. This project provides a lightweight intelligence layer that helps answer:

- Which customers are most at risk?
- What customer segments need different retention actions?
- What revenue is currently exposed to churn risk?
- What action should a customer-success manager take next?

## Features

- Upload customer interaction CSV files or use the included synthetic sample dataset.
- Clean and validate customer records.
- Calculate churn-risk scores from behavioural and sentiment signals.
- Segment customers by risk and value.
- Generate retention recommendations for each customer.
- Train an optional logistic regression churn classifier when labelled `churned` data is available.
- Explore KPIs, risk distribution, segment scatter plots and a prioritised retention queue in Streamlit.

## System Architecture

```text
CSV data / uploaded data
        |
        v
Data validation and preprocessing
        |
        v
Risk scoring + optional churn classifier
        |
        v
Customer segmentation + recommendation rules
        |
        v
Streamlit dashboard + enriched CSV outputs
```

## Dataset

The repository includes a synthetic customer interaction dataset:

```text
data/sample_customer_interactions.csv
```

Fields include:

- customer ID, industry and plan,
- tenure and monthly spend,
- recent support tickets,
- sentiment score,
- product usage score,
- days since last login,
- NPS score,
- synthetic churn label.

The sample data is realistic enough for demonstration, but it is not production customer data.

## Model Approach

The project includes two layers:

1. A deterministic risk scoring engine that produces a 0-100 risk score from interpretable customer signals.
2. An optional scikit-learn logistic regression classifier for datasets with churn labels.

The rule-based risk layer keeps the dashboard explainable. The classifier layer demonstrates how the same dataset can support predictive modelling when labelled outcomes are available.

## Sample Results

Metrics below are calculated from the included synthetic dataset:

| Metric | Value |
|---|---:|
| Customers | 300 |
| Average risk score | 17.41 |
| Labelled churn rate | 0.173 |
| High-risk customers | 10 |
| Medium-risk customers | 30 |
| Estimated monthly revenue at risk | GBP 1,757.05 |

Full sample outputs:

- `results/sample_metrics.json`
- `results/enriched_customer_risk_sample.csv`

## Dashboard Preview

![Dashboard preview](assets/dashboard_preview.svg)

## How To Run

Create an environment and install dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Generate the demo dataset and sample outputs:

```bash
python scripts/generate_sample_data.py
python scripts/generate_sample_outputs.py
```

Run the dashboard:

```bash
streamlit run app/streamlit_app.py
```

## Project Structure

```text
real-time-customer-insight-churn-platform/
  app/
    streamlit_app.py
  assets/
    dashboard_preview.svg
  data/
    sample_customer_interactions.csv
  reports/
    experiment_card.md
  results/
    enriched_customer_risk_sample.csv
    sample_metrics.json
  scripts/
    generate_sample_data.py
    generate_sample_outputs.py
  src/
    data_pipeline.py
    modeling.py
    risk_engine.py
  handshake_ai_showcase_submission.md
  requirements.txt
```

## Future Improvements

- Add SHAP explanations for model-level interpretability.
- Add time-series account health trends.
- Add anomaly detection for sudden drops in usage or sentiment.
- Add CRM export templates for customer-success teams.
- Add secure optional LLM-generated message drafts using environment variables only.
- Deploy the dashboard with a public demo once hosting is configured.

## Limitations

- The included dataset is synthetic and should not be treated as real customer behaviour.
- The risk score is designed for transparency and demonstration, not production decisioning.
- The optional classifier requires labelled churn data and proper validation before real use.
- Recommendations are rule-based and should be reviewed by a human team before action.

## License

MIT License.
