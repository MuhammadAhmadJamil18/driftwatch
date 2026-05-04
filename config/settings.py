from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_experiment_name: str = "driftwatch-fraud"
    mlflow_registered_model_name: str = "fraud-detector"

    drift_psi_threshold: float = 0.25
    drift_ks_threshold: float = 0.15
    perf_auc_decay_threshold: float = 0.05
    challenger_min_auc_delta: float = 0.02

    # Modern MLflow registry aliases (replaces deprecated stages).
    champion_alias: str = "champion"
    challenger_alias: str = "challenger"
    prediction_log_path: Path = ROOT / "data" / "predictions.jsonl"

    reference_data_path: Path = ROOT / "data" / "reference.parquet"
    current_data_path: Path = ROOT / "data" / "current.parquet"
    drift_report_path: Path = ROOT / "reports" / "drift_report.json"

    slack_webhook_url: str = ""
    prefect_api_url: str = "http://localhost:4200/api"

    feature_columns: list[str] = [
        "amount",
        "time_since_last_tx",
        "merchant_risk_score",
        "distance_from_home",
        "device_trust_score",
    ]
    target_column: str = "is_fraud"


settings = Settings()
