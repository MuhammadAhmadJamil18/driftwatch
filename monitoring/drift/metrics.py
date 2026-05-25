"""Native drift metrics (PSI, KS) - no Evidently dependency required."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def _psi(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
    """Population Stability Index between two numeric samples."""
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]
    if len(expected) < buckets or len(actual) < buckets:
        return 0.0

    breakpoints = np.percentile(expected, np.linspace(0, 100, buckets + 1))
    breakpoints = np.unique(breakpoints)
    if len(breakpoints) < 2:
        return 0.0

    expected_perc = np.histogram(expected, bins=breakpoints)[0] / max(len(expected), 1)
    actual_perc = np.histogram(actual, bins=breakpoints)[0] / max(len(actual), 1)

    eps = 1e-6
    expected_perc = np.clip(expected_perc, eps, None)
    actual_perc = np.clip(actual_perc, eps, None)
    return float(np.sum((actual_perc - expected_perc) * np.log(actual_perc / expected_perc)))


def _ks_statistic(reference: np.ndarray, current: np.ndarray) -> float:
    """Two-sample KS statistic (0 = identical, 1 = no overlap)."""
    reference = reference[~np.isnan(reference)]
    current = current[~np.isnan(current)]
    if len(reference) < 2 or len(current) < 2:
        return 0.0
    result = stats.ks_2samp(reference, current, method="auto")
    return float(result.statistic)


def compute_feature_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    feature_columns: list[str],
) -> tuple[dict[str, float], dict[str, float]]:
    """Return per-feature PSI and KS dictionaries."""
    psi_scores: dict[str, float] = {}
    ks_scores: dict[str, float] = {}
    for col in feature_columns:
        if col not in reference.columns or col not in current.columns:
            continue
        ref = reference[col].astype(float).values
        cur = current[col].astype(float).values
        psi_scores[col] = _psi(ref, cur)
        ks_scores[col] = _ks_statistic(ref, cur)
    return psi_scores, ks_scores
