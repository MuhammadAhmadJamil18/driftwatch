
from ml.data.generate import generate_dataset
from monitoring.drift.check_drift import compute_drift
from monitoring.drift.metrics import compute_feature_drift


def test_feature_drift_metrics():
    reference = generate_dataset(n_samples=2000, drift_factor=0.0, seed=1)
    current = generate_dataset(n_samples=2000, drift_factor=0.8, seed=2)
    psi, ks = compute_feature_drift(reference, current, reference.columns[:5].tolist())
    assert len(psi) > 0
    assert all(v >= 0 for v in psi.values())


def test_drift_detected_on_shifted_data():
    reference = generate_dataset(n_samples=3000, drift_factor=0.0, seed=1)
    current = generate_dataset(n_samples=2000, drift_factor=0.8, seed=2)
    report = compute_drift(reference, current)
    assert report.drift_detected


def test_no_drift_on_stable_distribution():
    reference = generate_dataset(n_samples=3000, drift_factor=0.0, seed=42)
    current = generate_dataset(n_samples=2000, drift_factor=0.0, seed=99)
    report = compute_drift(reference, current)
    assert report.drift_detected is False
