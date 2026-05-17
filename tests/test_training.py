import os
from pathlib import Path

import mlflow
import pytest

from config.settings import settings
from ml.data.generate import save_reference


@pytest.fixture
def local_mlflow(tmp_path):
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    mlflow.set_tracking_uri(uri)
    os.environ["MLFLOW_TRACKING_URI"] = uri
    settings.mlflow_tracking_uri = uri
    return uri


def _sklearn_available() -> bool:
    try:
        from sklearn.ensemble import GradientBoostingClassifier  # noqa: F401
        return True
    except ImportError:
        return False


@pytest.mark.skipif(not _sklearn_available(), reason="sklearn unavailable on this host")
def test_pipeline_trains(local_mlflow, tmp_path):
    from ml.training.train import build_pipeline, evaluate, load_training_data

    ref_path = tmp_path / "ref.parquet"
    save_reference(ref_path, n_samples=1000)
    settings.reference_data_path = Path(ref_path)

    X, y = load_training_data(ref_path)
    pipe = build_pipeline()
    pipe.fit(X, y)
    metrics = evaluate(pipe, X, y)
    assert metrics["roc_auc"] > 0.5
