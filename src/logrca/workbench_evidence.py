"""Read-only evidence views for the active in-memory Workbench snapshot."""
from collections import OrderedDict
from threading import Lock
from uuid import uuid4
import math

from fastapi import HTTPException


_views = OrderedDict()
_lock = Lock()


def evidence_rows(telemetry, key):
    if not telemetry:
        return []
    cutoff = float(telemetry['observation_start'])
    rows = []
    for row in telemetry.get(key, []):
        if not isinstance(row, dict):
            continue
        stamp = row.get('time')
        if not isinstance(stamp, (int, float)) or not math.isfinite(stamp) or stamp >= cutoff:
            continue
        rows.append(row)
    return sorted(rows, key=lambda row: row['time'], reverse=True)[:500]


def publish(result, telemetry=None, snapshot=None):
    names = result['names']
    cutoff = telemetry['observation_start'] if telemetry else None
    protocols = {
        (e['caller'], e['callee']): e.get('protocol', 'unknown')
        for e in (telemetry or {}).get('dependencies', [])
        if float(e['time']) < cutoff
    }
    graph = {
        'nodes': [{'id': name, 'name': name, 'kind': 'Service'} for name in names],
        'edges': [
            {'id': f'call-{a}-{b}', 'src': names[a], 'dst': names[b], 'rel': 'CALL',
             'protocol': protocols.get((names[a], names[b]), 'unknown'),
             'provenance': result.get('edge_source', 'user-provided' if telemetry else 'snapshot')}
            for a, b in result['edges']
        ],
        'metrics': (snapshot or {}).get('diagnostic_evidence', {}),
        'early_anomaly': [name for name, score in zip(names,(snapshot or {}).get('max_z',[]))
                          if score >= 3],
    }
    spans = evidence_rows(telemetry, 'spans')
    logs = evidence_rows(telemetry, 'logs')
    view = {'dkg': graph, 'trace': {'spans': spans, 'logs': logs}, 'spans': {'spans': spans}, 'logs': {'logs': logs}}
    key = uuid4().hex
    with _lock:
        _views[key] = (cutoff, view)
        if len(_views) > 24:
            _views.popitem(last=False)
    result['evidence_id'] = key


def read(key, section):
    if section not in {'dkg', 'trace', 'spans', 'logs'}:
        raise HTTPException(404, 'Unknown evidence section')
    with _lock:
        item = _views.get(key)
    if item is None:
        raise HTTPException(404, 'Evidence expired or unavailable')
    cutoff, views = item
    return {'case_key': key, 'cutoff': cutoff, **views[section]}
