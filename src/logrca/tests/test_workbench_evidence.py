import pytest
from fastapi.testclient import TestClient

from logrca.api import app
from logrca.workbench_evidence import publish


@pytest.mark.parametrize(
    "section,keys",
    [
        ("dkg", {"nodes", "edges", "metrics", "early_anomaly"}),
        ("trace", {"spans", "logs"}),
        ("spans", {"spans"}),
        ("logs", {"logs"}),
    ],
)
def test_workbench_evidence_views(section, keys):
    client = TestClient(app)
    result = {"names": ["front", "cart"], "edges": [[0, 1]]}
    early = {"service": "cart", "time": -1}
    late = {"service": "cart", "time": 0}
    publish(result, {"observation_start": 0, "spans": [early, late], "logs": [early, late]})
    response = client.get(f"/api/v3/workbench/evidence/{result['evidence_id']}/{section}")
    assert response.status_code == 200
    data = response.json()
    assert set(data) == keys | {"case_key", "cutoff"}
    for key in keys & {"spans", "logs"}:
        assert data[key] == [early]
    if section == "dkg":
        assert data["edges"][0]["src"] == "front"
        assert data["edges"][0]["dst"] == "cart"


def test_sample_evidence_explains_missing_spans_and_logs():
    client = TestClient(app)
    result = client.get("/api/v3/workbench/sample").json()
    base = f"/api/v3/workbench/evidence/{result['evidence_id']}"
    assert client.get(base + "/trace").json()["spans"] == []
    assert client.get(base + "/logs").json()["logs"] == []
    assert len(client.get(base + "/dkg").json()["nodes"]) == len(result["names"])
    timeline = client.get(base + "/timeline").json()
    assert len(timeline["frames"]) == 20
    assert any(frame["nodes"] for frame in timeline["frames"])
    assert timeline["has_spans"] is False
