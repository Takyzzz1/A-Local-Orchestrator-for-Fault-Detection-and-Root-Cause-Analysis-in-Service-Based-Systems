"""Serve a deterministic propagation baseline with explicit evidence masks."""

from math import exp


def analyze_impact(graph, metrics, root):
    from logrca.e2e import propagation

    ids = {node["uid"] for node in graph["nodes"]}
    known = isinstance(root, str) and root in ids and graph["available"]["cutoff_time"]
    hops = {row["uid"]: row["hop"] for row in propagation(graph, root)} if known else {}
    if known:
        hops[root] = 0
    nodes = []
    for uid in sorted(ids):
        hop = hops.get(uid)
        measured = bool(metrics.get(uid))
        nodes.append(
            {
                "uid": uid,
                "status": "missing_telemetry"
                if not measured
                else ("degraded" if known else "abstain"),
                "hop": hop,
                "graph_score": exp(-0.7 * hop) if measured and hop is not None else None,
                "impact_probability": None,
                "onset_rank": None,
                "calibrated_confidence": None,
            }
        )
    return {
        "source": "baseline_bfs_hop_decay",
        "root_source": "caller_supplied" if known else "unavailable",
        "candidate_root_uid": root if known else None,
        "nodes": nodes,
        "reachable": [
            {"uid": uid, "hop": hop}
            for uid, hop in sorted(hops.items(), key=lambda item: (item[1], item[0]))
            if hop > 0
        ],
    }, "degraded" if known else "abstain"
