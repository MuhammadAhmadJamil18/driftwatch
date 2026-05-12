"""Train fraud detector and register with MLflow Model Registry."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config.settings import settings
from ml.data.generate import save_reference


def build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        [("num", StandardScaler(), settings.feature_columns)],
        remainder="drop",
    )
    clf = GradientBoostingClassifier(
        n_estimators=120,
        max_depth=4,
        learning_rate=0.08,
        random_state=42,
    )
    return Pipeline([("preprocess", preprocessor), ("clf", clf)])


def load_training_data(path: Path | None = None) -> tuple[pd.DataFrame, pd.Series]:
    path = path or settings.reference_data_path
    if not path.exists():
        save_reference(path)
    df = pd.read_parquet(path)
    X = df[settings.feature_columns]
    y = df[settings.target_column]
    return X, y


def evaluate(model: Pipeline, X, y) -> dict[str, float]:
    proba = model.predict_proba(X)[:, 1]
    preds = model.predict(X)
    return {
        "roc_auc": float(roc_auc_score(y, proba)),
        "pr_auc": float(average_precision_score(y, proba)),
        "f1": float(f1_score(y, preds)),
        "precision": float(precision_score(y, preds, zero_division=0)),
        "recall": float(recall_score(y, preds, zero_division=0)),
    }


def train_and_log(
    register: bool = False,
    run_name: str = "champion-train",
    data_path: Path | None = None,
) -> str:
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)

    X, y = load_training_data(data_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    pipeline = build_pipeline()

    with mlflow.start_run(run_name=run_name) as run:
        pipeline.fit(X_train, y_train)
        train_metrics = evaluate(pipeline, X_train, y_train)
        test_metrics = evaluate(pipeline, X_test, y_test)

        for k, v in train_metrics.items():
            mlflow.log_metric(f"train_{k}", v)
        for k, v in test_metrics.items():
            mlflow.log_metric(f"test_{k}", v)

        mlflow.log_params(
            {
                "model_type": "GradientBoostingClassifier",
                "n_features": len(settings.feature_columns),
                "features": json.dumps(settings.feature_columns),
                "training_data": str(data_path or settings.reference_data_path),
                "n_train_rows": len(X_train),
            }
        )

        mlflow.sklearn.log_model(
            pipeline,
            artifact_path="model",
            registered_model_name=settings.mlflow_registered_model_name if register else None,
        )

        run_id = run.info.run_id
        print(f"Run ID: {run_id}")
        print(f"Test ROC-AUC: {test_metrics['roc_auc']:.4f}")

        if register:
            client = mlflow.tracking.MlflowClient()
            versions = client.search_model_versions(
                f"name='{settings.mlflow_registered_model_name}'"
            )
            latest = max(int(v.version) for v in versions)
            client.set_registered_model_alias(
                name=settings.mlflow_registered_model_name,
                alias=settings.champion_alias,
                version=str(latest),
            )
            print(f"Registered v{latest} -> @{settings.champion_alias}")

    return run_id


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--register", action="store_true", help="Register model in MLflow")
    parser.add_argument("--run-name", default="champion-train")
    args = parser.parse_args()
    train_and_log(register=args.register, run_name=args.run_name)


if __name__ == "__main__":
    main()
