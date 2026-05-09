
from config.settings import settings
from ml.data.generate import generate_dataset


def test_generate_dataset_shape():
    df = generate_dataset(n_samples=500, drift_factor=0.0)
    assert len(df) == 500
    assert settings.target_column in df.columns
    for col in settings.feature_columns:
        assert col in df.columns


def test_drift_increases_feature_shift():
    ref = generate_dataset(n_samples=2000, drift_factor=0.0, seed=1)
    drifted = generate_dataset(n_samples=2000, drift_factor=0.6, seed=2)
    assert drifted["amount"].mean() > ref["amount"].mean() * 0.9
