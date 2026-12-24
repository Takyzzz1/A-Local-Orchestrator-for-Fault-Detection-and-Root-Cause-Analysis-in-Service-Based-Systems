import hashlib
import json

import numpy as np

from report_prompt_e import parity
from run_prompt_e import OUT, c, choose_threshold


def test_risk_coverage_keeps_ties_together():
    confidence = np.array([.95, .8, .8, .7])
    correct = np.array([True, True, False, False])
    assert choose_threshold(confidence, correct, .85) == .95
    assert choose_threshold(confidence, np.zeros(4, dtype=bool), .70) is None


def test_prompt_e_frozen_checkpoint_parity():
    original = c.OUT/'FREEZE.json'
    assert hashlib.sha256(original.read_bytes()).hexdigest() == original.with_suffix('.sha256').read_text().strip()
    updated = OUT/'FREEZE_v2.json'
    decision = OUT/'E_RESULTS.json'
    if decision.exists():
        result = json.loads(decision.read_bytes())
        assert updated.exists() == bool(result['impact']['winner'] or result['role']['winner'])
    if updated.exists():
        assert hashlib.sha256(updated.read_bytes()).hexdigest() == updated.with_suffix('.sha256').read_text().strip()
        a, b = (json.loads(file.read_bytes()) for file in (original, updated))
        for key in ('fault', 'root'):
            assert a['pipeline'][key] == b['pipeline'][key]
            path = (c.OUT / f'GNN-{key}.joblib').as_posix()
            assert a['checkpoints'][path] == b['checkpoints'][path]
    assert all(result['exact_logit_parity'] for result in parity().values())


def test_v3_default_shows_workbench():
    from fastapi.testclient import TestClient
    from logrca.api import app

    client = TestClient(app)
    current = client.get('/v3/')
    assert current.status_code == 200
    assert current.content == client.get('/v3/index.html').content
    assert '/v3/frozen.html' not in current.text
    assert 'id="graphStage"' in current.text
    assert 'id="pasteInput"' in current.text
    assert 'Incident Workbench' in client.get('/v3/index.html').text
