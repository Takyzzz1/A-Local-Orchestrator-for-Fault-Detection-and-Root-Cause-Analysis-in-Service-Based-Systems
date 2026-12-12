from pathlib import Path
import json

from fastapi.testclient import TestClient

from logrca.api import app
from logrca.workbench_evidence import publish


def test_demo_timeline_preserves_prediction_and_cutoff():
    source = Path("demo/checkout-incident-full/checkout-incident-full.json")
    with TestClient(app) as client:
        response = client.post("/api/v3/frozen-analysis", json={
            "scope": "new", "method": "p1", "telemetry": json.loads(source.read_bytes()),
        })
        response.raise_for_status()
        result = response.json()
        assert result["names"][result["stages"]["root"]["root"]] == "payment-db"
        response = client.get(f"/api/v3/workbench/evidence/{result['evidence_id']}/timeline")
        response.raise_for_status()
        timeline = response.json()
        frames = timeline["frames"]
        assert len(frames) == 20
        assert all(f["model_visible"] == (f["end"] <= 60) for f in frames)
        assert len(timeline["channels"]) == 7
        assert any(e["age"] == 0 and (e["src"], e["dst"]) == ("frontend", "api-gateway")
                   for f in frames if f["start"] < 0 for e in f["edges"])
        zero = next(f for f in frames if f["start"] == 0)
        assert max(z for node in zero["nodes"] if node["id"] == "payment-db"
                   for z in node["z"] if z is not None) >= 3


def test_prepared_snapshot_reports_missing_time_series():
    result = {"names": ["service"], "edges": []}
    publish(result)
    with TestClient(app) as client:
        response = client.get(f"/api/v3/workbench/evidence/{result['evidence_id']}/timeline")
        assert response.status_code == 200
        assert response.json()["frames"] == []
        assert response.json()["reason"]
