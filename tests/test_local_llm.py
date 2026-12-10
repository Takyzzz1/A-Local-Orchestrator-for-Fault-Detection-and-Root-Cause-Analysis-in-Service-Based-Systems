from copy import deepcopy

from fastapi.testclient import TestClient

from logrca.api import app
from logrca.local_llm import (
    SECTIONS,
    _build_claims,
    _dispatch,
    _validate_call,
    _valid_windows,
    validate_explanation,
)


def test_invalid_tool_call_is_rejected_before_execution():
    context = {"tool_results": {}, "graph": {"nodes": []}}

    result = _dispatch(context, "delete_snapshot", {})

    assert result["gate"] == {"passed": False, "tool_executed": False}
    assert result["error"]["code"] == "unknown_tool"
    assert context["tool_results"] == {}


def test_tool_schemas_reject_extra_arguments_and_require_valid_root():
    assert _validate_call("run_fault", {"shell": "whoami"}) == (False, "arguments_do_not_match_schema")
    assert _validate_call("predict_impact", {}) == (False, "arguments_do_not_match_schema")
    assert _validate_call("predict_impact", {"root_uid": ""}) == (False, "root_uid_must_be_nonempty_string")


def test_gnn1_gate_requires_three_windows_with_timestamps_before_cutoff():
    row = [0.0] * 73
    document = {
        "cutoff_time": "2026-12-05T10:00:00Z",
        "replay_contract": {
            "gnn1_mode": "full",
            "gnn1_windows": [row, row, row],
            "gnn1_window_end_times": [
                "2026-12-05T09:30:00Z",
                "2026-12-05T09:40:00Z",
                "2026-12-05T09:50:00Z",
            ],
        },
    }

    assert _valid_windows(document)
    document["replay_contract"]["gnn1_window_end_times"][2] = "2026-12-05T10:00:00Z"
    assert not _valid_windows(document)


def test_postcheck_keeps_only_cited_tool_claims_and_matches_numbers():
    evidence_id = "ev:tool:run_fault"
    results = {
        "run_fault": {
            "status": "abstain",
            "evidence_ids": [evidence_id],
            "raw": {"snapshot_node_count": 3},
        },
        "rank_root": {"status": "abstain", "evidence_ids": ["ev:tool:rank_root"], "raw": {}},
        "predict_impact": {"status": "missing_telemetry", "evidence_ids": ["ev:tool:predict_impact"], "raw": {}},
        "advise": {"status": "degraded", "evidence_ids": ["ev:tool:advise"], "raw": {"actions": []}},
    }
    catalog = _build_claims(results)
    selection = {section: [] for section in SECTIONS}
    selection["what_happened"] = ["fault_status", "not-in-allowlist"]
    selection["suspected_root"] = ["root_unavailable"]
    selection["impact_scope"] = ["impact_missing"]
    selection["certainty_and_unknowns"] = ["unknown_status"]
    selection["first_checks"] = ["playbook_missing"]

    checked = validate_explanation(selection, catalog, results)
    sentence = checked["sections"]["what_happened"][0]
    assert "[ev:tool:run_fault]" in sentence["text"]
    assert "3 thực thể" in sentence["text"]
    assert checked["unsupported_numbers"] == 0
    assert checked["dropped_unsupported_sentences"] == 1
    assert checked["unsourced_sentence_count"] == 0

    tampered = deepcopy(catalog)
    tampered["fault_status"]["text"] = "Snapshot có 999 thực thể."
    checked = validate_explanation(selection, tampered, results)
    assert checked["sections"]["what_happened"] == []
    assert checked["unsupported_numbers"] == 1
    assert checked["hallucinated_claim_count"] == 3


def test_local_llm_ui_and_deterministic_api_work_without_model():
    client = TestClient(app)
    snapshot = {
        "schema_version": "logrca-e2e-v1",
        "cluster_snapshot": [
            {"kind": "Pod", "apiVersion": "v1", "kind_trusted": True, "metadata": {"uid": "pod-a", "name": "api"}}
        ],
    }

    assert client.get("/llm").status_code == 200
    response = client.post("/api/llm/analyze", json={"snapshot": snapshot, "enabled": False})

    assert response.status_code == 200
    payload = response.json()
    assert payload["mode"] == "deterministic"
    assert payload["stages"] == {"gnn0": "NOT RUN", "gnn3": "NOT RUN"}
    assert all(result["status"] in {"ok", "abstain", "degraded", "missing_telemetry"} for result in payload["tools"].values())
