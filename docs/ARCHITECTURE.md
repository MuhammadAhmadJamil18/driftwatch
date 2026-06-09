# DriftWatch Architecture

## Design Principles

1. **Observable by default** — every prediction logged, every drift check persisted, every promotion audited.
2. **Fail-safe governance** — challenger must beat champion within tolerance; no silent regressions.
3. **Portfolio-ready** — runs locally in Docker, demos in < 10 minutes, tells a complete MLOps story.

## Data Flow

```mermaid
sequenceDiagram
    participant Client
    participant API as FastAPI
    participant MLflow
    participant Store as Prediction Log
    participant Evidently
    participant Prefect
    participant Slack

    Client->>API: POST /predict
    API->>MLflow: Load @champion model
    API->>Client: fraud_probability
    API->>Store: append JSONL

    Note over Evidently: Scheduled or triggered
    Evidently->>Store: Read reference vs current
    Evidently-->>Slack: PSI/KS breach alert

    Prefect->>Evidently: drift_check task
    Prefect->>MLflow: train challenger
    Prefect->>MLflow: champion/challenger gate
    alt promoted
        Prefect->>MLflow: move @champion alias
        Prefect-->>Slack: promotion alert
    else rejected
        Prefect-->>Slack: rollback alert
    end
    API->>MLflow: hot-reload on next request
```

## Component Contracts

### MLflow Model Registry

| Alias | Purpose |
|-------|---------|
| `@champion` | Model served by API (moves on promotion) |
| `@challenger` | Candidate under evaluation |

Previous champions remain as immutable versions, so rollback is just moving the
alias back. Each run logs: `test_roc_auc`, `test_f1`, feature list, training params.

### Drift Detection

Evidently `DataDriftPreset` computes per-feature drift scores. Breach if:

- PSI ≥ `DRIFT_PSI_THRESHOLD` (default 0.25)
- KS-derived score ≥ `DRIFT_KS_THRESHOLD` (default 0.15)
- Relative AUC decay ≥ `PERF_AUC_DECAY_THRESHOLD` (default 5%)

### Champion/Challenger Gate

```
promote IF challenger.test_roc_auc >= champion.test_roc_auc - CHALLENGER_MIN_AUC_DELTA
```

Default delta = 0.02 (2pp tolerance for noise).

## Demo Script (Interview)

1. Show Grafana dashboard (latency, fraud rate).
2. `python -m monitoring.simulate_traffic --n 3000` — stable traffic.
3. `python -m monitoring.simulate_traffic --n 3000 --drift` — inject shift.
4. `python -m monitoring.drift.check_drift` — show PSI breach + Slack alert.
5. `python -m pipelines.retraining.flow` — full retrain loop in ~2 min.
6. Open MLflow UI — lineage from run → version → @champion alias.
7. `curl -X POST localhost:8000/reload` — API picks up new champion.

## Production Hardening (roadmap)

- [ ] Feast feature store for training/serving parity
- [ ] S3/MinIO artifact store for MLflow
- [ ] Kubernetes + Argo CD deployment
- [ ] Shadow mode challenger (serve both, compare offline)
- [ ] BentoML for multi-model routing
