import sys
import pytest

sys.path.insert(0, "scripts")

import train_a4
from scripts.verify_a4_inference import ATOL, METRIC_ATOL, verify
from logrca.a4_inference import prepare_a4_incident, predict_a4_incident


@pytest.mark.requires_sealed_bundle(reason="requires sealed evaluation bundle (not published)")
def test_a4_adapter_reproduces_dev_predictions_and_t3_saved_metrics():
    result = verify()

    assert result["status"] == "REPRODUCED"
    assert result["development"]["rows"] == 168
    assert result["development"]["prediction_max_abs_difference"] <= ATOL
    assert result["t3_holdouts"]["v4"]["rows"] == 108
    assert result["t3_holdouts"]["v5"]["rows"] == 30
    assert result["t3_holdouts"]["v4"]["saved_metric_max_abs_difference"] <= METRIC_ATOL
    assert result["t3_holdouts"]["v5"]["saved_metric_max_abs_difference"] <= METRIC_ATOL


def test_a4_adapter_fails_closed_for_missing_cutoff_and_late_graph():
    missing = {
        "cohort": "v4",
        "candidates": ["a", "b", "c"],
        "downstream": ["d", "e", "f", "g"],
        "dependency_edges": [{"source": "a", "target": "d"}],
    }
    assert prepare_a4_incident(missing)["status"] == "missing_telemetry"

    late = {**missing, "prediction_cutoff": 1.0, "edges_available_at": 2.0}
    result = predict_a4_incident(late)
    assert result["status"] == "degraded"
    assert "not available by" in result["reason"]


@pytest.mark.requires_sealed_bundle(reason="requires sealed evaluation bundle (not published)")
def test_a4_prediction_contract_contains_scores_and_evidence_ids():
    from logrca.a4_inference import predict_a4_incident

    policy, _ = train_a4.policy()
    row = train_a4.development(policy)[0]
    result = predict_a4_incident(row)

    assert result["status"] in {"ok", "degraded"}
    assert isinstance(result["fault_logit"], float)
    assert len(result["root_ranking"]) == 3
    assert len(result["impact_per_node"]) == 4
    assert result["evidence_ids"]["all"]
    assert all(item.startswith("ev:a4:") for item in result["evidence_ids"]["all"])
