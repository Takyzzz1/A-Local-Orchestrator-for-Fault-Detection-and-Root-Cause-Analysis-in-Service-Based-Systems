"""Cutoff-scoped Kubernetes evidence shared by feature preparation and serving."""

from __future__ import annotations

from collections import defaultdict, deque
from datetime import datetime, timezone
from time import perf_counter


VERSION = "logrca-e2e-v1"
BLOCKS = ("events", "metrics", "logs", "probes", "context")


def instant(value, field):
    if not isinstance(value, str):
        raise ValueError(f"{field}: expected a timezone-aware ISO timestamp")
    try:
        t = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if t.utcoffset() is None:
            raise ValueError
        return t.astimezone(timezone.utc)
    except ValueError as exc:
        raise ValueError(f"{field}: expected a timezone-aware ISO timestamp") from exc


def prepare_graph(document):
    from logrca.advisor import CATALOG

    if not isinstance(document, dict):
        raise ValueError("input: expected an object")
    if document.get("schema_version", VERSION) != VERSION:
        raise ValueError("schema_version: unsupported version")
    snapshot = document.get("cluster_snapshot")
    if isinstance(snapshot, dict):
        snapshot = snapshot.get("items")
    if not isinstance(snapshot, list):
        raise ValueError("cluster_snapshot: expected array or Kubernetes List with items")
    cutoff = instant(document["cutoff_time"], "cutoff_time") if "cutoff_time" in document else None
    nodes, raw, stamps = {}, {}, {}
    hidden_aliases = set()
    for i, obj in enumerate(snapshot):
        if not isinstance(obj, dict) or not isinstance(obj.get("metadata"), dict):
            raise ValueError(f"cluster_snapshot[{i}].metadata: expected an object")
        meta = obj["metadata"]
        uid = meta.get("uid")
        if not isinstance(uid, str) or not uid.strip():
            raise ValueError(f"cluster_snapshot[{i}].metadata.uid: expected a nonempty UID")
        if uid in raw or uid in hidden_aliases:
            raise ValueError(f"cluster_snapshot[{i}].metadata.uid: duplicate UID")
        if obj.get("kind") == "Secret":
            hidden_aliases.add(uid)
            continue
        if "available_at" in obj:
            when = instant(obj["available_at"], f"cluster_snapshot[{i}].available_at")
            if cutoff is not None and when >= cutoff:
                hidden_aliases.add(uid)
                continue
        kind = obj.get("kind")
        api = obj.get("apiVersion")
        if kind is not None and not isinstance(kind, str):
            raise ValueError(f"cluster_snapshot[{i}].kind: expected a string")
        if api is not None and not isinstance(api, str):
            raise ValueError(f"cluster_snapshot[{i}].apiVersion: expected a string")
        authority = bool(kind and api and obj.get("kind_trusted") is True)
        nodes[uid] = {
            "uid": uid,
            "type": {"group": api.rpartition("/")[0], "kind": kind} if authority else None,
            "type_source": "declared API capture" if authority else None,
        }
        raw[uid] = obj
        stamps[uid] = when if "available_at" in obj else None
    evidence = {}
    available = {"cluster_snapshot": True, "cutoff_time": cutoff is not None}
    for name in BLOCKS:
        block = document.get(name)
        if block is not None and (
            not isinstance(block, dict) or type(block.get("available")) is not bool
        ):
            raise ValueError(f"{name}.available: expected a boolean")
        usable = bool(block and block["available"] and cutoff is not None)
        if block and block["available"]:
            stamp = instant(block.get("available_at"), f"{name}.available_at")
            usable = usable and stamp < cutoff
        records = block.get("items", []) if block else []
        if not isinstance(records, list):
            raise ValueError(f"{name}.items: expected an array")
        accepted = []
        for j, row in enumerate(records):
            if not isinstance(row, dict):
                raise ValueError(f"{name}.items[{j}]: expected an object")
            if usable and row.get("uid") in nodes:
                when = instant(
                    row.get("available_at", block["available_at"]),
                    f"{name}.items[{j}].available_at",
                )
                observed = instant(
                    row.get("observed_at", row.get("available_at", block["available_at"])),
                    f"{name}.items[{j}].observed_at",
                )
                if observed > when:
                    raise ValueError(f"{name}.items[{j}]: observation occurs after availability")
                if when < cutoff:
                    exposed = {"uid": row["uid"], "time": observed.isoformat()}
                    reason = row.get("reason")
                    if name == "events" and isinstance(reason, str) and reason in CATALOG:
                        exposed["reason"] = reason
                    accepted.append(exposed)
        evidence[name] = accepted
        available[name] = usable
    edges = {}
    if cutoff is not None:
        indexes = defaultdict(list)
        for uid, obj in raw.items():
            m = obj["metadata"]
            if (
                obj.get("kind_trusted") is True
                and stamps[uid] is not None
                and isinstance(m.get("name"), str)
            ):
                indexes[m.get("namespace", "default"), obj.get("kind"), m["name"]].append(uid)

        def record(u, v, relation, field):
            if u != v and stamps[u] is not None and stamps[v] is not None:
                edges[u, v, relation] = (field, max(stamps[u], stamps[v]))

        def named(u, kind, name, field):
            if not isinstance(kind, str) or not isinstance(name, str):
                return
            namespace = raw[u]["metadata"].get("namespace", "default")
            ids = indexes[namespace, kind, name]
            if len(ids) == 1:
                record(u, ids[0], "reference", field)

        for uid, obj in raw.items():
            if stamps[uid] is None:
                continue
            for ref in obj["metadata"].get("ownerReferences", []) or []:
                parent = ref.get("uid") if isinstance(ref, dict) else None
                if (
                    isinstance(parent, str)
                    and parent in nodes
                    and parent != uid
                    and stamps[parent] is not None
                ):
                    record(parent, uid, "ownership", "metadata.ownerReferences.uid")
            # EndpointSlice targetRef UID supplies observed routing evidence,
            # without guessing endpoints from names or class-shaped labels.
            if obj.get("kind") == "EndpointSlice" and obj.get("kind_trusted") is True:
                for ep in obj.get("endpoints") or []:
                    target = (ep.get("targetRef") or {}).get("uid")
                    if (
                        isinstance(target, str)
                        and target in nodes
                        and target != uid
                        and stamps[target] is not None
                    ):
                        record(uid, target, "reference", "endpoints.targetRef.uid")
            if obj.get("kind_trusted") is not True:
                continue
            spec = obj.get("spec") or {}
            if obj.get("kind") == "Pod":
                for volume in spec.get("volumes") or []:
                    ref = volume.get("persistentVolumeClaim") or {}
                    named(
                        uid,
                        "PersistentVolumeClaim",
                        ref.get("claimName"),
                        "spec.volumes.persistentVolumeClaim.claimName",
                    )
            if obj.get("kind") == "HorizontalPodAutoscaler":
                ref = spec.get("scaleTargetRef") or {}
                if ref.get("apiVersion") == "apps/v1" and ref.get("kind") in (
                    "Deployment",
                    "StatefulSet",
                ):
                    named(uid, ref["kind"], ref.get("name"), "spec.scaleTargetRef")
            if obj.get("kind") == "RoleBinding":
                ref = obj.get("roleRef") or {}
                if ref.get("apiGroup") == "rbac.authorization.k8s.io" and ref.get("kind") == "Role":
                    named(uid, "Role", ref.get("name"), "roleRef")
            if obj.get("kind") == "Service":
                selector = spec.get("selector")
                if isinstance(selector, dict) and selector:
                    for target, pod in raw.items():
                        labels = pod["metadata"].get("labels") or {}
                        if (
                            pod.get("kind") == "Pod"
                            and pod.get("kind_trusted") is True
                            and pod["metadata"].get("namespace", "default")
                            == obj["metadata"].get("namespace", "default")
                            and all(
                                isinstance(v, str) and labels.get(k) == v
                                for k, v in selector.items()
                            )
                        ):
                            record(uid, target, "selection", "spec.selector / metadata.labels")
    return {
        "nodes": [nodes[k] for k in sorted(nodes)],
        "edges": [
            {
                "source": u,
                "target": v,
                "relation": r,
                "evidence_field": edges[u, v, r][0],
                "available_at": edges[u, v, r][1].isoformat(),
            }
            for u, v, r in sorted(edges)
        ],
        "available": available,
        "evidence": evidence,
    }


def fit_input_graph(document):
    """Training adapter entry point. Supervision is supplied separately."""
    return prepare_graph(document)


def propagation(graph, root):
    adjacency = defaultdict(set)
    for edge in graph["edges"]:
        adjacency[edge["source"]].add(edge["target"])
    distance = {root: 0}
    queue = deque([root])
    while queue:
        u = queue.popleft()
        for v in sorted(adjacency[u]):
            if v not in distance:
                distance[v] = distance[u] + 1
                queue.append(v)
    return [
        {"uid": uid, "hop": depth}
        for uid, depth in sorted(distance.items(), key=lambda x: (x[1], x[0]))
        if uid != root
    ]


def diffusion(graph, root):
    """Personalized graph reachability scores, with restart at the candidate root."""
    nexts = defaultdict(set)
    for edge in graph["edges"]:
        nexts[edge["source"]].add(edge["target"])
    mass = {root: 1.0}
    for _ in range(20):
        new = defaultdict(float, {root: 0.2})
        for uid, p in mass.items():
            targets = sorted(nexts[uid]) or [root]
            for v in targets:
                new[v] += 0.8 * p / len(targets)
        mass = dict(new)
    return [
        {"uid": uid, "graph_score": score}
        for uid, score in sorted(mass.items(), key=lambda pair: (-pair[1], pair[0]))
        if uid != root
    ]


def analyze(document):
    from logrca.advisor import recommendations
    from logrca.preprocess import prepare, VERSION as PREPROCESS_VERSION
    from logrca.propagation import analyze_impact
    from logrca.app_wiring import gnn0_predictions, gnn1_status, gnn2_status

    start = perf_counter()
    prepared = prepare(document)
    prepared["_document"] = document
    graph = prepared["graph"]
    available = graph["available"]

    def stage(
        result,
        state,
        why,
        version=None,
        checkpoint_sha256=None,
        calibrated_confidence=None,
        compatible=None,
    ):
        return {
            "result": result,
            "status": state,
            "reason": why,
            "available_inputs": available,
            "model_version": version,
            "checkpoint_sha256": checkpoint_sha256,
            "calibrated_confidence": calibrated_confidence,
            "compatible": compatible,
        }

    resolved = sum(node["type"] is not None for node in graph["nodes"])
    root = document.get("candidate_root_uid")
    impact, impact_status = analyze_impact(graph, prepared["gnn1"], root)
    gnn1 = gnn1_status({**prepared, "candidate_root_uid": root})
    gnn2 = gnn2_status({**prepared, "candidate_root_uid": root}, gnn1)
    gnn0 = gnn0_predictions(prepared)
    return {
        "schema_version": VERSION,
        "preprocess_version": PREPROCESS_VERSION,
        "elapsed_ms": round((perf_counter() - start) * 1000, 3),
        "stages": {
            "gnn0": stage(
                {
                    "nodes": graph["nodes"],
                    "top_k": gnn0.get("top_k", []),
                    "resolver_untrusted_nodes": gnn0.get(
                        "resolver_untrusted_nodes", len(graph["nodes"]) - resolved
                    ),
                    "compatible": gnn0["compatible"],
                    "missing_features": gnn0["missing_features"],
                    "source": gnn0["source"],
                    "scores": gnn0.get("top_k"),
                },
                gnn0["status"],
                gnn0["reason"]
                if "reason" in gnn0
                else "Resolver trước; checkpoint GNN0-I chỉ dùng khi cổng COHORT-26 sandbox tương thích.",
                gnn0["model_version"],
                gnn0["checkpoint_sha256"],
                gnn0["calibrated_confidence"],
                gnn0["compatible"],
            ),
            "dkg": stage(
                {"nodes": graph["nodes"], "edges": graph["edges"]},
                "ok" if available["cutoff_time"] else "degraded",
                "Cutoff-scoped references"
                if available["cutoff_time"]
                else "No explicit cutoff; relations withheld.",
                "dkg-v3-foundation",
            ),
            "gnn1": stage(
                {
                    "eligible_mode": gnn1["eligible_mode"],
                    "scores": gnn1["scores"],
                    "compatible": gnn1["compatible"],
                    "missing_features": gnn1["missing_features"],
                    "source": gnn1["source"],
                },
                gnn1["status"],
                "GNN1-I cần đủ ba cửa sổ và layout tensor độc lập-v1; thiếu thì không chạy.",
                gnn1["model_version"],
                gnn1["checkpoint_sha256"],
                gnn1["calibrated_confidence"],
                gnn1["compatible"],
            ),
            "gnn2": stage(
                {
                    "ranking": gnn2["ranking"],
                    "compatible": gnn2["compatible"],
                    "missing_features": gnn2["missing_features"],
                    "source": gnn2["source"],
                },
                gnn2["status"],
                "GNN2-I chỉ chạy sau GNN1 và khi ứng viên có tensor 86-width; chưa đủ nên abstain.",
                gnn2["model_version"],
                gnn2["checkpoint_sha256"],
                gnn2["calibrated_confidence"],
                gnn2["compatible"],
            ),
            "propagation": stage(
                impact,
                impact_status,
                "GNN-P graph-hop baseline. Impact probability and onset are unestimated.",
                "gnn-p-baseline-v1",
                compatible=False,
            ),
            "gnn3": stage(None, "abstain", "Action ranking BLOCKED: no verified action outcomes."),
            "advisor": stage(
                recommendations(graph, impact),
                "degraded",
                "Advisory review only; no verified cause or remediation label.",
                "rules-v1",
            ),
        },
    }
