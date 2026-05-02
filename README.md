# DriftWatch

**Production MLOps platform** — monitors deployed models, detects data & concept drift, and triggers automated retraining with champion/challenger governance.

```
┌─────────────┐     ┌──────────────┐     ┌─────────────────┐
│  FastAPI    │────▶│  Prometheus  │────▶│    Grafana      │
│  Serving    │     │  + Evidently │     │  Dashboards     │
└──────┬──────┘     └──────┬───────┘     └─────────────────┘
       │                   │
       │ predictions       │ PSI / KS / AUC decay
       ▼                   ▼
┌─────────────┐     ┌──────────────┐     ┌─────────────────┐
│   MLflow    │◀────│   Prefect    │────▶│  Slack Alerts   │
│  Registry   │     │  Retrain DAG │     │                 │
└─────────────┘     └──────────────┘     └─────────────────┘
```

## Use Case: Credit Card Fraud Detection

Binary classifier on transaction features. Reference distribution is the training set; live traffic is simulated and can be **shifted** to trigger drift.

## Flex Stats (portfolio talking points)

| Metric | Target |
|--------|--------|
| End-to-end retrain loop | **< 5 min** (local Docker) |
| Drift detection | **PSI ≥ 0.25** on any feature |
| Performance decay | **AUC drop ≥ 5%** vs champion |
| Rollback | Auto-reject challenger if AUC < champion − 2% |
| Lineage | Full MLflow run → model version → promotion audit |

## Quick Start

```bash
# 1. Copy env and start infrastructure
cp .env.example .env
docker compose up -d

# 2. Create venv and install
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt

# 3. Train champion model and register in MLflow
python -m ml.training.train --register

# 4. Start API
uvicorn serving.api.main:app --reload --port 8000

# 5. Simulate production traffic (optional drift injection)
python -m monitoring.simulate_traffic --n 5000 --drift

# 6. Run drift check (fires Slack + Prefect if threshold breached)
python -m monitoring.drift.check_drift

# 7. Trigger retraining pipeline manually
python -m pipelines.retraining.flow
```

**Endpoints:** `http://localhost:8000/docs` · MLflow `http://localhost:5000` · Grafana `http://localhost:3000` · Prefect `http://localhost:4200`

## Architecture

### Components

| Layer | Tech | Role |
|-------|------|------|
| Training | scikit-learn + MLflow | Experiment tracking, model registry, lineage |
| Serving | FastAPI | `/predict`, `/health`, Prometheus metrics |
| Monitoring | Native PSI/KS + Evidently (optional HTML) | Distribution & performance decay |
| Orchestration | Prefect 2 | Drift-triggered retrain DAG |
| Governance | Champion/Challenger gate | Promote only if challenger beats champion |
| Observability | Prometheus + Grafana | Latency, drift scores, model version |
| Alerts | Slack webhook | Drift breach, retrain start/complete, rollback |
| CI/CD | GitHub Actions | Lint, test, train smoke, Docker build |

### Drift Thresholds (configurable via `.env`)

- `DRIFT_PSI_THRESHOLD=0.25` — Population Stability Index per feature
- `DRIFT_KS_THRESHOLD=0.15` — Kolmogorov-Smirnov statistic
- `PERF_AUC_DECAY_THRESHOLD=0.05` — Relative AUC drop vs reference window

### Champion/Challenger Gate

1. Retrain on latest labeled window
2. Evaluate challenger on holdout
3. Promote if `challenger_auc >= champion_auc - 0.02`
4. Otherwise rollback (champion alias unchanged, alert sent)

## Project Layout

```
driftwatch/
├── ml/                 # Training, evaluation, data generation
├── serving/            # FastAPI inference API
├── monitoring/         # Evidently drift, traffic simulation, metrics
├── pipelines/          # Prefect retraining flows
├── infrastructure/     # Grafana, Prometheus, MLflow configs
├── tests/
└── .github/workflows/  # CI/CD
```

## Environment Variables

See `.env.example` for all options. Required for full stack:

- `MLFLOW_TRACKING_URI` — default `http://localhost:5000`
- `SLACK_WEBHOOK_URL` — optional; logs to console if unset
- `PREFECT_API_URL` — default `http://localhost:4200/api`

## License

MIT
