"""Drift detection with native PSI/KS + optional Evidently HTML report."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from config.settings import settings
from monitoring.alerts import send_alert
from monitoring.drift.metrics import compute_feature_drift


@dataclass
class DriftReport:
    timestamp: str
    drift_detected: bool
    performance_decay: bool
    feature_psi: dict[str, float]
    feature_ks: dict[str, float]
    reference_auc: float | None
    current_auc: float | None
    auc_decay: float | None
    breached_features: list[str]
    reasons: list[str]


def _compute_auc_decay(
    reference: pd.DataFrame,
    current: pd.DataFrame,
) -> tuple[float | None, float | None, float | None, bool]:
    target = settings.target_column
    if target not in reference.columns or target not in current.columns:
        return None, None, None, False
    if "fraud_probability" not in current.columns:
        return None, None, None, False

    from sklearn.metrics import roc_auc_score

    y_ref = reference[target]
    y_cur = current[target]
    ref_auc = cur_auc = None

    if len(y_ref.unique()) > 1 and "fraud_probability" in reference.columns:
        ref_auc = float(roc_auc_score(y_ref, reference["fraud_probability"]))
    if len(y_cur.unique()) > 1:
        cur_auc = float(roc_auc_score(y_cur, current["fraud_probability"]))

    if ref_auc and cur_auc and ref_auc > 0:
        decay = (ref_auc - cur_auc) / ref_auc
        return ref_auc, cur_auc, decay, decay >= settings.perf_auc_decay_threshold
    return ref_auc, cur_auc, None, False


def _try_evidently_report(reference: pd.DataFrame, current: pd.DataFrame, output_dir: Path) -> None:
    """Best-effort Evidently HTML report when the library is available."""
    try:
        from evidently.legacy.pipeline.column_mapping import ColumnMapping
        from evidently.legacy.report import Report
        from evidently.presets import DataDriftPreset

        mapping = ColumnMapping(
            target=settings.target_column,
            numerical_features=settings.feature_columns,
        )
        report = Report(metrics=[DataDriftPreset(columns=settings.feature_columns)])
        report.run(reference_data=reference, current_data=current, column_mapping=mapping)
        output_dir.mkdir(parents=True, exist_ok=True)
        report.save_html(str(output_dir / "drift_report.html"))
    except Exception:
        pass


def compute_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
) -> DriftReport:
    feature_psi, feature_ks = compute_feature_drift(
        reference, current, settings.feature_columns
    )

    breached: list[str] = []
    reasons: list[str] = []

    for feat, psi in feature_psi.items():
        if psi >= settings.drift_psi_threshold:
            breached.append(feat)
            reasons.append(f"PSI breach on {feat}: {psi:.3f} >= {settings.drift_psi_threshold}")

    for feat, ks in feature_ks.items():
        if ks >= settings.drift_ks_threshold and feat not in breached:
            breached.append(feat)
            reasons.append(f"KS breach on {feat}: {ks:.3f} >= {settings.drift_ks_threshold}")

    ref_auc, cur_auc, auc_decay, performance_decay = _compute_auc_decay(reference, current)
    if performance_decay and ref_auc and cur_auc and auc_decay is not None:
        reasons.append(
            f"AUC decay: {auc_decay:.1%} (ref={ref_auc:.3f}, cur={cur_auc:.3f})"
        )

    drift_detected = len(breached) > 0 or performance_decay

    return DriftReport(
        timestamp=datetime.now(UTC).isoformat(),
        drift_detected=drift_detected,
        performance_decay=performance_decay,
        feature_psi=feature_psi,
        feature_ks=feature_ks,
        reference_auc=ref_auc,
        current_auc=cur_auc,
        auc_decay=auc_decay,
        breached_features=breached,
        reasons=reasons,
    )


def run_check(
    reference_path: Path | None = None,
    current_path: Path | None = None,
    output_path: Path | None = None,
    alert: bool = True,
) -> DriftReport:
    reference_path = reference_path or settings.reference_data_path
    current_path = current_path or settings.current_data_path
    output_path = output_path or settings.drift_report_path

    reference = pd.read_parquet(reference_path)
    current = pd.read_parquet(current_path)

    report = compute_drift(reference, current)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")

    _try_evidently_report(reference, current, output_path.parent)

    if alert and report.drift_detected:
        send_alert(
            title="Drift Threshold Breached",
            message="\n".join(report.reasons),
            fields={
                "breached_features": ", ".join(report.breached_features) or "performance",
                "timestamp": report.timestamp,
            },
            severity="critical",
        )

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run drift check (PSI/KS)")
    parser.add_argument("--no-alert", action="store_true")
    args = parser.parse_args()
    report = run_check(alert=not args.no_alert)
    print(json.dumps(asdict(report), indent=2))
    raise SystemExit(1 if report.drift_detected else 0)


if __name__ == "__main__":
    main()
