from ml.evaluation.gate import GateResult

# Gate logic is integration-tested via MLflow; unit test the decision boundary concept.


def test_gate_result_dataclass():
    r = GateResult(
        promoted=False,
        champion_auc=0.92,
        challenger_auc=0.88,
        reason="rollback",
    )
    assert r.promoted is False
    assert r.challenger_auc < r.champion_auc
