import pytest
from fastapi.testclient import TestClient

from logrca.api import app


def test_incident_catalog_labels_scope_and_tier():
    client = TestClient(app)
    response = client.get("/api/replay/incidents")
    assert response.status_code == 200
    rows = response.json()["incidents"]
    assert len(rows) == 306
    assert {row["data_tier"] for row in rows} == {"v4 simpler", "v5 harder"}
    assert {row["prediction_scope"] for row in rows} == {"in-sample", "out-of-sample"}
    assert (
        len(
            client.get(
                "/api/replay/incidents", params={"cohort": "v4", "scope": "out-of-sample"}
            ).json()["incidents"]
        )
        == 108
    )
    assert (
        len(
            client.get(
                "/api/replay/incidents", params={"cohort": "v5", "scope": "out-of-sample"}
            ).json()["incidents"]
        )
        == 30
    )


@pytest.mark.requires_sealed_bundle(reason="requires sealed evaluation bundle (not published)")
def test_incident_replay_runs_shared_adapter_and_returns_evidence_and_trivial_rule():
    client = TestClient(app)
    row = client.get(
        "/api/replay/incidents", params={"cohort": "v5", "scope": "out-of-sample"}
    ).json()["incidents"][0]
    response = client.get(f"/api/replay/incident/{row['incident_id']}")
    assert response.status_code == 200
    replay = response.json()
    assert replay["status"] in {"ok", "degraded"}
    assert replay["data_tier"] == "v5 harder"
    assert replay["prediction_scope"] == "out-of-sample"
    assert replay["root_ranking"]
    assert replay["impact_per_node"]
    assert replay["evidence_ids"]["all"]
    assert "root_uid" in replay["trivial_rule"]
    assert replay["checkpoint_sha256"]


def test_replay_rejects_unknown_incident():
    assert TestClient(app).get("/api/replay/incident/not-a-fixture").status_code == 404
