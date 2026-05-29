"""Simulate production traffic via API and build current monitoring dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import httpx

from config.settings import settings
from ml.data.generate import generate_dataset


def simulate(
    n: int = 1000,
    drift: bool = False,
    api_url: str = "http://localhost:8000",
    output: Path | None = None,
) -> Path:
    output = output or settings.current_data_path
    output.parent.mkdir(parents=True, exist_ok=True)

    df = generate_dataset(n_samples=n, drift_factor=0.6 if drift else 0.0, seed=99)
    features = df[settings.feature_columns].to_dict(orient="records")

    batch_size = 50
    proba_col: list[float] = []

    with httpx.Client(base_url=api_url, timeout=30.0) as client:
        for i in range(0, len(features), batch_size):
            batch = features[i : i + batch_size]
            resp = client.post("/predict", json={"transactions": batch})
            resp.raise_for_status()
            preds = resp.json()["predictions"]
            proba_col.extend(p["fraud_probability"] for p in preds)

    df["fraud_probability"] = proba_col
    df.to_parquet(output, index=False)

    log_path = settings.prediction_log_path
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        for _, row in df.iterrows():
            f.write(json.dumps(row.to_dict()) + "\n")

    print(f"Simulated {n} predictions -> {output}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", type=int, default=1000)
    parser.add_argument("--drift", action="store_true")
    parser.add_argument("--api-url", default="http://localhost:8000")
    args = parser.parse_args()
    simulate(n=args.n, drift=args.drift, api_url=args.api_url)


if __name__ == "__main__":
    main()
