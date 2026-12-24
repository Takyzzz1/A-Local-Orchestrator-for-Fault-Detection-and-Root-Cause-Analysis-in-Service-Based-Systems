from logrca.app_v3_routes import runtime
from logrca.app_wiring import checkpoint_runtime_gate
from logrca.api import app


def test_runtime_reports_frozen_checkpoints_and_not_run_models():
    result = runtime()
    assert result["checkpoints"]["verified"] is True
    assert result["gnn3"] == "NOT RUN"
    assert result["gnn0_corpus_b"] == "NOT RUN"
    assert set(result["checkpoints"]["checkpoints"]) == {
        "all-dev-graph.pt",
        "all-dev-edge_free.pt",
        "all-dev-shuffled.pt",
    }


def test_api_registers_local_v3_routes_before_legacy_routes():
    routes = [(route.path, route.name) for route in app.routes if hasattr(route, "path")]
    assert ("/", "local_index") in routes
    assert ("/api/runtime", "runtime") in routes
    assert ("/api/replay/summary", "replay_summary") in routes
    assert routes.index(("/", "local_index")) < routes.index(("/", "index"))


def test_gate_rejects_missing_and_incompatible_inputs():
    missing = checkpoint_runtime_gate(None, "fault")
    incompatible = checkpoint_runtime_gate(
        {
            "schema": "wrong",
            "node_features": [[0] * 5],
            "feature_width": 5,
            "edge_index": [[0], [0]],
        },
        "fault",
    )
    assert missing["status"] == "abstain" and not missing["compatible"]
    assert incompatible["status"] == "abstain" and not incompatible["compatible"]


def test_gate_requires_exact_feature_width():
    invalid = checkpoint_runtime_gate(
        {"schema": "logrca-a4-node-v1", "node_features": [[0] * 4], "feature_width": 4}, "root"
    )
    assert invalid["status"] == "missing_telemetry" and not invalid["compatible"]


def test_gate_verifies_a4_impact_input():
    valid_shape = checkpoint_runtime_gate(
        {
            "schema": "logrca-a4-node-v1",
            "node_features": [[0] * 6],
            "feature_width": 6,
            "edge_index": [[0], [0]],
        },
        "impact",
    )
    assert valid_shape["compatible"] is True
    assert valid_shape["status"] == "ok"


def test_gate_rejects_missing_edges_and_nonfinite_features():
    missing_edges = checkpoint_runtime_gate(
        {"schema": "logrca-a4-node-v1", "node_features": [[0] * 5], "feature_width": 5}, "fault"
    )
    nonfinite = checkpoint_runtime_gate(
        {
            "schema": "logrca-a4-node-v1",
            "node_features": [[float("nan"), 0, 0, 0, 0]],
            "feature_width": 5,
            "edge_index": [[0], [0]],
        },
        "root",
    )
    assert missing_edges["status"] == "missing_telemetry" and not missing_edges["compatible"]
    assert nonfinite["status"] == "abstain" and not nonfinite["compatible"]
