"""Champion/challenger promotion gate."""

from __future__ import annotations

from dataclasses import dataclass

import mlflow
from mlflow.tracking import MlflowClient

from config.settings import settings


@dataclass
class GateResult:
    promoted: bool
    champion_auc: float
    challenger_auc: float
    reason: str
    challenger_version: str | None = None


def get_champion_auc(client: MlflowClient) -> tuple[float | None, str | None]:
    """Return (test_roc_auc, version) for the current champion model."""
    try:
        version = client.get_model_version_by_alias(
            settings.mlflow_registered_model_name, settings.champion_alias
        )
    except Exception:
        return None, None
    if version is None:
        return None, None
    run = client.get_run(version.run_id)
    auc = run.data.metrics.get("test_roc_auc")
    return (float(auc) if auc is not None else None), version.version


def evaluate_gate(challenger_run_id: str) -> GateResult:
    """
    Promote challenger if test_roc_auc >= champion_auc - delta.
    First model (no champion) always promotes.
    """
    client = MlflowClient(settings.mlflow_tracking_uri)
    challenger_run = client.get_run(challenger_run_id)
    challenger_auc = float(challenger_run.data.metrics["test_roc_auc"])

    champion_auc, champion_version = get_champion_auc(client)

    if champion_auc is None:
        return GateResult(
            promoted=True,
            champion_auc=0.0,
            challenger_auc=challenger_auc,
            reason="No existing champion - auto-promote first model",
        )

    delta = settings.challenger_min_auc_delta
    if challenger_auc >= champion_auc - delta:
        return GateResult(
            promoted=True,
            champion_auc=champion_auc,
            challenger_auc=challenger_auc,
            reason=f"Challenger AUC {challenger_auc:.4f} >= champion {champion_auc:.4f} - {delta}",
        )

    return GateResult(
        promoted=False,
        champion_auc=champion_auc,
        challenger_auc=challenger_auc,
        reason=(
            f"Rollback: challenger AUC {challenger_auc:.4f} below "
            f"champion {champion_auc:.4f} - {delta}"
        ),
    )


def promote_challenger(run_id: str) -> str:
    """Register run as a new version and move the champion alias to it."""
    client = MlflowClient(settings.mlflow_tracking_uri)
    result = mlflow.register_model(
        f"runs:/{run_id}/model",
        settings.mlflow_registered_model_name,
    )
    client.set_registered_model_alias(
        name=settings.mlflow_registered_model_name,
        alias=settings.champion_alias,
        version=result.version,
    )
    return result.version
