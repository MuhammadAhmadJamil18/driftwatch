"""Synthetic credit-card fraud dataset with controllable drift."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from config.settings import settings

RNG = np.random.default_rng(42)


# Fixed reference statistics (mean, std) used to standardize features before the
# logit. Keeping these constant means a uniform distribution shift in the current
# window changes the z-scores, producing genuine concept drift (not just data drift).
_REF_STATS = {
    "amount": (40.0, 38.0),
    "time_since_last_tx": (24.0, 24.0),
    "merchant_risk_score": (0.286, 0.16),
    "distance_from_home": (10.0, 7.0),
    "device_trust_score": (0.8, 0.12),
}


def _fraud_probability(
    df: pd.DataFrame, weights: np.ndarray, intercept: float
) -> np.ndarray:
    """Standardize features against reference stats, then apply a logistic model."""
    z = np.column_stack(
        [
            (df[col].values - _REF_STATS[col][0]) / _REF_STATS[col][1]
            for col in settings.feature_columns
        ]
    )
    logits = intercept + z @ weights
    return 1 / (1 + np.exp(-logits))


def generate_dataset(
    n_samples: int = 10_000,
    drift_factor: float = 0.0,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate transaction features with a learnable fraud signal.

    drift_factor: 0 = reference distribution; >0 shifts feature distributions and
    the decision boundary, producing both data drift (PSI/KS) and performance decay.
    """
    rng = np.random.default_rng(seed)
    # Higher amount, risk, and distance raise fraud odds; higher device trust lowers it.
    base_weights = np.array([0.7, 0.4, 1.1, 0.6, -1.0])

    amount = rng.lognormal(mean=3.5 + drift_factor * 0.3, sigma=0.8, size=n_samples)
    time_since_last = rng.exponential(scale=24 + drift_factor * 10, size=n_samples)
    merchant_risk = rng.beta(2 + drift_factor, 5, size=n_samples)
    distance = rng.gamma(shape=2, scale=5 + drift_factor * 3, size=n_samples)
    device_trust = rng.beta(max(8 - drift_factor, 1.0), 2, size=n_samples)

    df = pd.DataFrame(
        {
            "amount": amount,
            "time_since_last_tx": time_since_last,
            "merchant_risk_score": merchant_risk,
            "distance_from_home": distance,
            "device_trust_score": device_trust,
        }
    )

    # Intercept tuned for a ~10% base fraud rate; drift rotates the decision boundary.
    shifted_weights = base_weights * (1 + drift_factor * 0.25)
    intercept = -3.4
    p_fraud = _fraud_probability(df, shifted_weights, intercept)
    df[settings.target_column] = rng.binomial(1, p_fraud).astype(int)
    return df


def save_reference(path: Path | None = None, n_samples: int = 10_000) -> Path:
    path = path or settings.reference_data_path
    path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_dataset(n_samples=n_samples, drift_factor=0.0)
    df.to_parquet(path, index=False)
    return path


def save_current(path: Path | None = None, n_samples: int = 5_000, drift: bool = False) -> Path:
    path = path or settings.current_data_path
    path.parent.mkdir(parents=True, exist_ok=True)
    drift_factor = 0.6 if drift else 0.0
    df = generate_dataset(n_samples=n_samples, drift_factor=drift_factor, seed=99)
    df.to_parquet(path, index=False)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate reference/current datasets")
    parser.add_argument("--reference", action="store_true", help="Write reference dataset")
    parser.add_argument("--current", action="store_true", help="Write current dataset")
    parser.add_argument("--drift", action="store_true", help="Inject drift into current set")
    parser.add_argument("-n", type=int, default=10_000)
    args = parser.parse_args()

    if args.reference or not (args.reference or args.current):
        p = save_reference(n_samples=args.n)
        print(f"Reference saved: {p} ({args.n} rows)")
    if args.current:
        p = save_current(n_samples=args.n, drift=args.drift)
        print(f"Current saved: {p} ({args.n} rows, drift={args.drift})")


if __name__ == "__main__":
    main()
