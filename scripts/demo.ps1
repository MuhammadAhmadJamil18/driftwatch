# DriftWatch end-to-end demo (Windows PowerShell)
$ErrorActionPreference = "Stop"

Write-Host "=== DriftWatch Demo ===" -ForegroundColor Cyan

Write-Host "`n[1/6] Starting infrastructure..."
docker compose up -d mlflow postgres prefect prometheus grafana

Write-Host "`n[2/6] Generating reference data and training champion..."
python -m ml.data.generate --reference -n 5000
$env:MLFLOW_TRACKING_URI = "http://localhost:5000"
python -m ml.training.train --register

Write-Host "`n[3/6] Start API in another terminal:"
Write-Host "  uvicorn serving.api.main:app --reload --port 8000" -ForegroundColor Yellow

Read-Host "Press Enter when API is running"

Write-Host "`n[4/6] Simulating drifted traffic..."
python -m monitoring.simulate_traffic -n 2000 --drift

Write-Host "`n[5/6] Running drift check..."
python -m monitoring.drift.check_drift

Write-Host "`n[6/6] Triggering retraining pipeline..."
python -m pipelines.retraining.flow

Write-Host "`n=== Demo complete ===" -ForegroundColor Green
Write-Host "MLflow:    http://localhost:5000"
Write-Host "Grafana:   http://localhost:3000 (admin/admin)"
Write-Host "Prefect:   http://localhost:4200"
Write-Host "API docs:  http://localhost:8000/docs"
