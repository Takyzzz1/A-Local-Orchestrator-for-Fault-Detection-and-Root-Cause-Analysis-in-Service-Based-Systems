"""Checksum-verified development snapshot inference for the local workbench."""

from collections import deque
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.special import expit, softmax

ROOT = Path(__file__).resolve().parents[2]
FREEZE = ROOT / "experiments/logrca-product-freeze-20261209/FREEZE.json"
FIXTURES = ROOT / "web/logrca-v3/prompt-d-fixtures"
MAX_NODES = 128


def checked(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch: {path.name}")
    return raw


@lru_cache(maxsize=1)
def engine():
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_prompt_c as c
    import refit_prompt_d_dense as d

    c.torch.set_num_threads(2)
    return c, d


def config():
    return json.loads(checked(FREEZE, FREEZE.with_suffix(".sha256").read_text().strip()))


def artifact(freeze, name):
    path = FREEZE.parent / name
    return checked(path, freeze["checkpoints"][path.relative_to(ROOT).as_posix()])


def checkpoint(freeze, name):
    from io import BytesIO
    import joblib

    return joblib.load(BytesIO(artifact(freeze, name)))


def selection(probability, threshold):
    return threshold is not None and probability >= threshold


def paths(edges, root, impact):
    """Find up to three directed paths to predicted affected nodes."""
    if root is None:
        return []
    route = {root: [root]}
    queue = deque([root])
    adjacency = {}
    for a, b in edges:
        adjacency.setdefault(a, []).append(b)
    while queue:
        a = queue.popleft()
        for b in sorted(adjacency.get(a, [])):
            if b not in route:
                route[b] = route[a] + [b]
                queue.append(b)
    scores = {}
    for row in impact:
        if row["affected"] and row["node"] in route and row["node"] != root:
            scores[row["node"]] = max(scores.get(row["node"], 0), row["confidence"])
    return [route[k] for k in sorted(scores, key=lambda n: (-scores[n], -len(route[n]), n))[:3]]


def validate(doc):
    names, case, edges = doc["names"], doc["case"], doc["edges"]
    n = len(names)
    if not 0 < n <= MAX_NODES or len(set(names)) != n or not all(isinstance(x, str) for x in names):
        raise ValueError("Catalog must contain 1–128 unique node names")
    if not all(len(e) == 2 and all(type(j) is int and 0 <= j < n for j in e) for e in edges):
        raise ValueError("Graph has an invalid caller or callee")
    return case, names, edges


def view(doc, field, shape):
    if field not in doc:
        raise ValueError(f"Missing cutoff features: {field}")
    x = np.asarray(doc[field], dtype=np.float32)
    if x.shape != shape or not np.isfinite(x).all():
        raise ValueError(f"Missing or invalid cutoff features: {field}")
    return x


def roles(freeze, names, metadata):
    for name in (
        "name_v2_candidates.py",
        "name_rule_v1.py",
        "name_rule_v2_mapping.json",
        "name_v2_llm_prompt.txt",
    ):
        p = f"scripts/{name}"
        checked(ROOT / p, freeze["checkpoints"][p])
    from name_v2_candidates import rule

    rows = []
    cfg = freeze["pipeline"]["role"]
    fields = ("image", "port", "env", "depends_on", "links")
    for i, name in enumerate(names):
        row = metadata.get(name, {})
        if not isinstance(row, dict) or any(
            not isinstance(row.get(field, []), list) for field in fields
        ):
            raise ValueError("Resolver metadata must contain manifest lists")
        verdict = rule(dict(name=name, **{field: row.get(field, []) for field in fields}))
        confidence = cfg["tier_probability"].get(verdict["tier"], 0.0)
        accepted = (
            not verdict["review"]
            and not verdict["low_confidence"]
            and selection(confidence, cfg["threshold"])
        )
        rows.append(
            dict(
                node=i,
                label=verdict["label"] if accepted else None,
                suggestion=verdict["label"],
                confidence=confidence,
                tier=verdict["tier"],
                abstain=not accepted,
            )
        )
    return dict(method="Resolver v2-rule", rows=rows)


def impact_rows(logits, scores, calibrator):
    p = expit(logits / calibrator["temperature"])
    return [
        dict(
            node=int(i),
            horizon=j + 1,
            affected=bool(v >= 0.5) if ok else None,
            confidence=float(max(v, 1 - v)),
            abstain=not ok,
        )
        for i in np.flatnonzero((scores >= 0) & (scores < 3))
        for j, v in enumerate(p[i])
        for ok in [selection(max(v, 1 - v), calibrator["threshold"])]
    ]


def analyze(doc, method="p1"):
    start = perf_counter()
    if method not in ("p1", "dense"):
        raise ValueError("Unknown method")
    case, names, edges = validate(doc)
    result = dict(
        case=case,
        names=names,
        edges=edges,
        method=method,
        mode="live",
        dataset="development – kiểm định chéo",
        stages={},
    )
    stages = result["stages"]

    def degraded(task, error):
        stages[task] = dict(status="degraded", abstain=True, reason=str(error))

    try:
        freeze = config()
        c, d = engine()
    except (ValueError, OSError, KeyError, ImportError) as error:
        for t in ("role", "fault", "root", "impact"):
            degraded(t, error)
        result.update(paths=[], cpu_seconds=perf_counter() - start)
        return result
    n = len(names)
    try:
        metadata = doc.get("manifest", {})
        if not isinstance(metadata, dict):
            raise ValueError("Resolver manifest must be keyed by service name")
        stages["role"] = roles(freeze, names, metadata)
    except (ValueError, OSError, KeyError) as error:
        degraded("role", error)
    try:
        bundle = checkpoint(freeze, "GNN-fault.joblib")
        width = bundle["checkpoint"]["rf"].n_features_in_ // 2
        fault = view(doc, "fault", (2, n, width))
        keys = [(case, i) for i in range(2)]
        raw = [
            (f"{case}-{i}", x, edges, np.expm1(x[:, :7]).max(axis=1), -1)
            for i, x in enumerate(fault)
        ]
        rows = c.frozen_sources("fault", bundle["checkpoint"], raw, keys)
        cfg = bundle["config"]
        p = expit(np.asarray(c.frozen_logits("fault", cfg, rows, keys)) / cfg["temperature"])
        conf = float(np.maximum(p, 1 - p).min())
        ok = selection(conf, cfg["threshold"])
        stages["fault"] = dict(
            method="P1",
            confidence=conf,
            abstain=not ok,
            threshold=cfg["threshold"],
            probabilities=p.tolist(),
            windows=[bool(v >= 0.5) for v in p] if ok else [],
        )
    except (ValueError, OSError, KeyError, RuntimeError) as error:
        degraded("fault", error)
    root = None
    try:
        z = view(doc, "max_z", (n,))
    except (ValueError, KeyError) as error:
        for t in ("root", "impact"):
            degraded(t, error)
        result.update(paths=[], cpu_seconds=perf_counter() - start)
        return result
    cfg = freeze["pipeline"]["impact"]
    primary = dict(
        method="max_z sớm",
        rows=impact_rows(np.repeat((z - cfg["offset"])[:, None], 3, axis=1), z, cfg),
    )
    if method == "p1":
        stages["impact"] = primary
    else:
        result["impact_primary"] = primary
    try:
        bundle = checkpoint(freeze, "GNN-root.joblib")
        static = view(doc, "old_root", (n, bundle["checkpoint"]["rf"].n_features_in_))
        width = (
            bundle["checkpoint"]["feature_width"]
            - 32
            - 3
            - bundle["checkpoint"]["projection"].n_components
        )
        x = view(doc, "root", (n, width))
        if method == "dense":
            dense = checkpoint(freeze, "P3-DENSE.joblib")
            row = dict(
                ids=list(range(n)),
                root=np.column_stack([x, np.zeros((n, 3))]),
                old_root=static,
                edges=edges,
                max_z=z,
            )
            data = {case: row}
            hint = int(np.argmax(dense["hint"].predict_proba(static)[:, 1]))
            a = d.predict_sources(
                "root", dense["root"], d.features(data, [case], "root", {}), [static]
            )
            b = d.predict_sources(
                "impact", dense["impact"], d.features(data, [case], "impact", {case: hint}), None
            )
            raw = d.logits("root", dense["heads"]["root"], d.inputs(a, b, [case])[0])
            forecast = d.logits("impact", dense["heads"]["impact"], d.inputs(b, a, [case])[0])
            stages["impact"] = dict(
                method="Late Fusion Dense",
                rows=impact_rows(forecast, z, dense["heads"]["impact"]),
                sources={
                    f"{t}:{k}": v.tolist()
                    for t, r in [("GNN2", a), ("GNN-P", b)]
                    for k, v in r[case].items()
                },
            )
            cfg = dense["heads"]["root"]
            sources = stages["impact"]["sources"]
        else:
            a = c.frozen_sources(
                "root", bundle["checkpoint"], [(case, x, edges, z, -1)], [case], [static]
            )
            cfg = bundle["config"]
            raw = c.frozen_logits("root", cfg, a, [case])[0]
            sources = {k: v.tolist() for k, v in a[case].items()}
        probability = softmax(raw / cfg["temperature"])
        i = int(np.argmax(probability))
        if selection(probability[i], cfg["threshold"]) and np.count_nonzero(raw == raw[i]) == 1:
            root = i
        candidates = [
            dict(node=int(j), confidence=float(probability[j]))
            for j in np.argsort(-probability)[:5]
        ]
        stages["root"] = dict(
            method="P1" if method == "p1" else "Late Fusion Dense",
            root=root,
            confidence=float(probability[i]),
            abstain=root is None,
            sources=sources,
            threshold=cfg["threshold"],
            candidates=candidates[:3],
            weights=cfg.get("weights", {}),
            ranking=candidates if root is not None else [],
        )
    except (ValueError, OSError, KeyError, RuntimeError) as error:
        degraded("root", error)
        if method == "dense":
            degraded("impact", error)
    result.update(
        paths=paths(edges, root, stages["impact"].get("rows", [])),
        cpu_seconds=perf_counter() - start,
    )
    return result
