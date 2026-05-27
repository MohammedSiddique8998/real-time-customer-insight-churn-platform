# Experiment Card

## Project

Real-Time Customer Insight & Churn Intelligence Platform

## Intended Use

Portfolio demonstration of customer analytics, churn-risk scoring, segmentation and retention recommendation workflows.

## Data

The repository uses a synthetic customer interaction dataset. It is safe to publish and does not contain real customer records.

## Methods

- Data validation and numeric feature cleanup.
- Interpretable churn-risk scoring.
- Value segmentation based on monthly spend.
- Retention recommendation rules based on customer signals.
- Optional logistic regression classifier for labelled churn data.
- Streamlit dashboard for interactive review.

## Metrics

Sample outputs include:

- total customers,
- average risk score,
- labelled churn rate,
- risk-band counts,
- estimated monthly revenue at risk.

## Ethical and Operational Notes

Customer-risk models should support human decision-making rather than automate customer treatment without review. Production use would require privacy review, monitoring, bias checks and validation on real operational data.

## Future Work

- Add model explanations.
- Add customer journey trend features.
- Add CRM action export.
- Add deployment-ready demo hosting.
