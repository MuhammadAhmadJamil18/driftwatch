from prometheus_client import Counter, Gauge, Histogram

PREDICTION_COUNT = Counter(
    "driftwatch_predictions_total",
    "Total predictions served",
    ["model_version"],
)
PREDICTION_LATENCY = Histogram(
    "driftwatch_prediction_latency_seconds",
    "Prediction latency",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)
FRAUD_FLAGGED = Counter(
    "driftwatch_fraud_flagged_total",
    "Transactions flagged as fraud",
)
MODEL_VERSION_GAUGE = Gauge(
    "driftwatch_model_version_info",
    "Currently loaded model version (numeric hash for info metric)",
    ["version"],
)
DRIFT_PSI_GAUGE = Gauge(
    "driftwatch_feature_psi",
    "PSI per feature from latest drift report",
    ["feature"],
)
DRIFT_BREACH_GAUGE = Gauge(
    "driftwatch_drift_breach",
    "1 if drift threshold breached, else 0",
)
