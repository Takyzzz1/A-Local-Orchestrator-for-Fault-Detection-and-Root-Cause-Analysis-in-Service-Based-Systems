import sys

sys.path.insert(0, "scripts")

from scripts.verify_a4_inference import ATOL, _assert_adapter_parity
from logrca.a4_inference import _inference_bundle, prepare_a4_incident, predict_a4_incident
from logrca.app_v3_routes import _fixtures


def test_a4_adapter_reproduces_dev_fixture_predictions():
    records = [row for row in _fixtures() if row["prediction_scope"] == "in-sample"]
    rows = [prepare_a4_incident(row["incident"])["feature_row"] for row in records]
    bundle, _, _ = _inference_bundle()
    assert len(rows) == 168
    assert _assert_adapter_parity(rows, bundle) <= ATOL


def test_a4_adapter_fails_closed_for_missing_cutoff_and_late_graph():
    missing = {
        "cohort": "v4", "candidates": ["a", "b", "c"],
        "downstream": ["d", "e", "f", "g"], "dependency_edges": [{"source": "a", "target": "d"}],
    }
    assert prepare_a4_incident(missing)["status"] == "missing_telemetry"

    late = {**missing, "prediction_cutoff": 1.0, "edges_available_at": 2.0}
    result = predict_a4_incident(late)
    assert result["status"] == "degraded"
    assert "not available by" in result["reason"]


def test_a4_prediction_contract_contains_scores_and_evidence_ids():
    from logrca.a4_inference import predict_a4_incident

    row = next(row["incident"] for row in _fixtures() if row["prediction_scope"] == "in-sample")
    result = predict_a4_incident(row)

    assert result["status"] in {"ok", "degraded"}
    assert isinstance(result["fault_logit"], float)
    assert len(result["root_ranking"]) == 3
    assert len(result["impact_per_node"]) == 4
    assert result["evidence_ids"]["all"]
    assert all(item.startswith("ev:a4:") for item in result["evidence_ids"]["all"])
