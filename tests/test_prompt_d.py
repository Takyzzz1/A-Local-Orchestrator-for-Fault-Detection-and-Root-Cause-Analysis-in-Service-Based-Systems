import json

import pytest

from logrca import prompt_d


@pytest.fixture(scope='module')
def snapshot():
    fixtures = json.loads((prompt_d.FIXTURES / 'index.json').read_bytes())
    return json.loads((prompt_d.FIXTURES / f"{fixtures[1]['id']}.json").read_bytes())


def test_frozen_method_switch(snapshot):
    p1 = prompt_d.analyze(snapshot, 'p1')
    dense = prompt_d.analyze(snapshot, 'dense')
    for response in (p1, dense):
        assert response['mode'] == 'live'
        assert response['dataset'] == 'development – kiểm định chéo'
        assert all(stage.get('status') != 'degraded' for stage in response['stages'].values())
        assert len(response['paths']) <= 3
        for path in response['paths']:
            assert all(list(e) in response['edges'] for e in zip(path, path[1:]))
    assert p1['stages']['fault'] == dense['stages']['fault']
    fault = p1['stages']['fault']
    assert len(fault['probabilities']) == 2
    assert fault['confidence'] == pytest.approx(min(max(q, 1 - q) for q in fault['probabilities']))
    assert fault['windows'] == ([] if fault['abstain'] else [q >= .5 for q in fault['probabilities']])
    assert p1['stages']['root']['method'] == 'P1'
    assert set(p1['stages']['root']['weights']) == {'GATv2_FULL', 'MLP', 'RF_full'}
    assert p1['stages']['impact']['method'] == 'max_z sớm'
    assert dense['stages']['root']['method'] == dense['stages']['impact']['method'] == 'Late Fusion Dense'
    assert 'GNN-P:max_z' in dense['stages']['root']['sources']


def test_checksum_rejection_and_missing_features(snapshot, monkeypatch):
    original = prompt_d.config

    def tampered():
        freeze = original()
        path = prompt_d.FREEZE.with_name('GNN-root.joblib').relative_to(prompt_d.ROOT).as_posix()
        freeze['checkpoints'][path] = '0' * 64
        return freeze

    monkeypatch.setattr(prompt_d, 'config', tampered)
    response = prompt_d.analyze({k: v for k, v in snapshot.items() if k != 'fault'})
    assert response['stages']['root']['abstain']
    assert 'SHA-256' in response['stages']['root']['reason']
    assert response['stages']['fault']['status'] == 'degraded'
    assert response['stages']['impact']['method'] == 'max_z sớm'


def test_demo_abstain():
    fixtures = json.loads((prompt_d.FIXTURES / 'index.json').read_bytes())
    doc = json.loads((prompt_d.FIXTURES / f"{fixtures[0]['id']}.json").read_bytes())
    stages = prompt_d.analyze(doc, fixtures[0].get('method', 'p1'))['stages']
    assert (stages['fault']['abstain'] or stages['root']['abstain'] or
            any(r['abstain'] for r in stages['impact']['rows'] + stages['role']['rows']))
    assert stages['fault'].get('status') != 'degraded'
    assert stages['root'].get('status') != 'degraded'
