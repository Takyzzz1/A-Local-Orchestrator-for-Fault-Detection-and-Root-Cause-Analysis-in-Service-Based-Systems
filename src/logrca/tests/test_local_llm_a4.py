import json
from pathlib import Path
import pytest

from logrca.local_llm import _context, _dispatch


ROOT = Path(__file__).resolve().parents[3]
CASE_FILE = ROOT / "docs/llm/local_llm_development_cases.jsonl"


def _case(category: str) -> dict:
    for line in CASE_FILE.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["category"] == category and row["snapshot"]["incident"]["cohort"] == "v4":
            return row
    raise AssertionError(f"No v4 {category} case in registered development set")


@pytest.mark.requires_sealed_bundle(reason="requires sealed evaluation bundle (not published)")
def test_llm_a4_tools_share_adapter_outputs_and_evidence():
    case = _case("ordinary")
    context = _context(case["snapshot"])
    fault = _dispatch(context, "run_fault", {})
    root = _dispatch(context, "rank_root", {})
    assert fault["status"] in {"ok", "degraded"}
    assert root["status"] == "ok"
    predicted_root = root["raw"]["root_uid"]
    assert predicted_root
    assert fault["raw"]["checkpoint_sha256"] == root["raw"]["checkpoint_sha256"]
    assert fault["evidence_ids"] and root["evidence_ids"]

    impact = _dispatch(context, "predict_impact", {"root_uid": predicted_root})
    assert impact["status"] == "ok"
    assert impact["raw"]["root_uid"] == predicted_root
    assert impact["raw"]["impact_per_node"]
    assert impact["raw"]["scores_calibrated"] is False
    assert impact["raw"]["checkpoint_sha256"] == fault["raw"]["checkpoint_sha256"]
    assert impact["gate"] == {"passed": True, "tool_executed": True}


def test_llm_a4_missing_probe_uses_shared_adapter_gate():
    case = _case("missing_features")
    context = _context(case["snapshot"])
    result = _dispatch(context, "run_fault", {})
    assert result["status"] == "missing_telemetry"
    assert result["gate"] == {"passed": False, "tool_executed": False}
    assert result["raw"]["missing_features"]
