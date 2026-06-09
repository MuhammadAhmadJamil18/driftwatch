# DriftWatch — Portfolio Narrative

## One-liner

> DriftWatch is an end-to-end MLOps platform that monitors a production fraud model, detects data drift via PSI/KS, and triggers automated retraining with champion/challenger governance — full lineage in MLflow.

## Problem

Deployed models decay silently. Data distributions shift, fraud patterns evolve, and without monitoring teams discover failures weeks later via revenue loss — not dashboards.

## Solution

| Capability | Implementation |
|------------|----------------|
| Model registry | MLflow with `@champion`/`@challenger` aliases |
| Serving | FastAPI + hot-reload from registry |
| Drift monitoring | Native PSI/KS + Evidently HTML reports |
| Auto-retrain | Prefect DAG triggered on threshold breach |
| Governance | Champion/challenger gate with auto-rollback |
| Observability | Prometheus metrics → Grafana |
| Alerts | Slack webhooks |
| CI/CD | GitHub Actions (lint, test, train smoke, Docker) |

## Metrics to Quote

- **< 5 min** end-to-end retrain loop (local)
- **PSI ≥ 0.25** triggers automated pipeline
- **2% AUC tolerance** on challenger promotion
- **100% lineage** — every model version linked to MLflow run + metrics

## Resume Bullet

*Built DriftWatch, a production MLOps platform detecting data/concept drift (Evidently PSI/KS) on a deployed fraud model, triggering Prefect retraining DAGs with champion/challenger gates, MLflow lineage, Grafana observability, and Slack alerting — reducing model recovery time from days to minutes.*

## Interview Talking Points

1. **Why PSI over just accuracy?** Accuracy lags; distribution shift is an early warning before labels arrive.
2. **Why champion/challenger?** Prevents auto-retrain from deploying a worse model during temporary drift.
3. **Why Prefect over Airflow?** Same DAG concepts, faster local setup; Airflow is a drop-in swap for enterprise.
4. **What would you add for real production?** Feature store, shadow deployment, data contracts, PagerDuty, canary releases.
