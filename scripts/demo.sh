#!/usr/bin/env bash
set -euo pipefail

echo "=== DriftWatch Demo ==="

echo "[1/6] Starting infrastructure..."
docker compose up -d mlflow postgres prefect prometheus grafana

echo "[2/6] Generating reference data and training champion..."
python -m ml.data.generate --reference -n 5000
export MLFLOW_TRACKING_URI=http://localhost:5000
python -m ml.training.train --register

echo "[3/6] Start API: uvicorn serving.api.main:app --reload --port 8000"
read -rp "Press Enter when API is running..."

echo "[4/6] Simulating drifted traffic..."
python -m monitoring.simulate_traffic -n 2000 --drift

echo "[5/6] Running drift check..."
python -m monitoring.drift.check_drift || true

echo "[6/6] Triggering retraining pipeline..."
python -m pipelines.retraining.flow

echo "=== Demo complete ==="
echo "MLflow:  http://localhost:5000"
echo "Grafana: http://localhost:3000"
echo "Prefect: http://localhost:4200"
