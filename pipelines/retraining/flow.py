"""
Prefect retraining DAG:
  drift check -> retrain challenger -> champion/challenger gate -> promote or rollback -> notify
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd
from prefect import flow, task

from config.settings import settings
from ml.data.generate import save_current, save_reference
from ml.evaluation.gate import evaluate_gate, promote_challenger
from ml.training.train import train_and_log
from monitoring.alerts import send_alert
from monitoring.drift.check_drift import run_check


@task(name="ensure-reference-data", retries=1)
def ensure_reference() -> str:
    path = save_reference()
    return str(path)


@task(name="collect-current-window", retries=1)
def collect_current(drift: bool = True) -> str:
    path = save_current(drift=drift)
    return str(path)


@task(name="drift-check")
def drift_check() -> dict:
    report = run_check(alert=False)
    return asdict(report)


@task(name="build-training-window")
def build_training_window() -> str:
    """
    Combine the reference set with the recent labeled window so the challenger
    adapts to the new distribution without forgetting historical patterns.
    """
    reference = pd.read_parquet(settings.reference_data_path)
    current = pd.read_parquet(settings.current_data_path)
    feature_cols = settings.feature_columns + [settings.target_column]
    current = current[[c for c in feature_cols if c in current.columns]]
    combined = pd.concat([reference, current], ignore_index=True)

    window_path = Path(settings.reference_data_path).with_name("training_window.parquet")
    combined.to_parquet(window_path, index=False)
    return str(window_path)


@task(name="train-challenger")
def train_challenger(data_path: str) -> str:
    return train_and_log(
        register=False, run_name="challenger-retrain", data_path=Path(data_path)
    )


@task(name="champion-challenger-gate")
def champion_gate(challenger_run_id: str) -> dict:
    return asdict(evaluate_gate(challenger_run_id))


@task(name="promote-model")
def promote(run_id: str) -> str:
    version = promote_challenger(run_id)
    return version


@task(name="notify")
def notify(title: str, message: str, severity: str = "info", **fields) -> None:
    send_alert(title, message, fields=fields or None, severity=severity)


@flow(name="driftwatch-retrain", log_prints=True)
def retrain_on_drift(skip_drift_check: bool = False, inject_drift: bool = True) -> dict:
    """
    End-to-end automated retraining loop.
    Returns audit dict for lineage tracking.
    """
    audit: dict = {"steps": []}

    ref = ensure_reference()
    audit["steps"].append({"ensure_reference": ref})

    cur = collect_current(drift=inject_drift)
    audit["steps"].append({"collect_current": cur})

    if not skip_drift_check:
        drift = drift_check()
        audit["drift_report"] = drift
        if not drift["drift_detected"]:
            notify(
                "Retrain Skipped",
                "No drift detected - pipeline exited without retraining.",
                severity="info",
            )
            return audit

        notify(
            "Drift Detected - Retraining Started",
            "\n".join(drift["reasons"]),
            severity="warning",
            breached_features=", ".join(drift["breached_features"]),
        )

    training_window = build_training_window()
    audit["steps"].append({"training_window": training_window})

    challenger_run_id = train_challenger(training_window)
    audit["challenger_run_id"] = challenger_run_id

    gate = champion_gate(challenger_run_id)
    audit["gate"] = gate

    if gate["promoted"]:
        version = promote(challenger_run_id)
        audit["promoted_version"] = version
        notify(
            "Challenger Promoted",
            gate["reason"],
            severity="info",
            version=version,
            challenger_auc=f"{gate['challenger_auc']:.4f}",
            champion_auc=f"{gate['champion_auc']:.4f}",
        )
    else:
        notify(
            "Challenger Rejected - Rollback",
            gate["reason"],
            severity="critical",
            challenger_auc=f"{gate['challenger_auc']:.4f}",
            champion_auc=f"{gate['champion_auc']:.4f}",
        )

    return audit


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-drift", action="store_true")
    parser.add_argument("--no-drift-inject", action="store_true")
    args = parser.parse_args()

    result = retrain_on_drift(
        skip_drift_check=args.skip_drift,
        inject_drift=not args.no_drift_inject,
    )
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
