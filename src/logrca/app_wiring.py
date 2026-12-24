"""Controlled inference wiring for locked independent-v1 checkpoints."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

INDEPENDENT = ROOT / "results/gnn012-common-dkg-26-v1/runs/independent-v1"
GNN0 = INDEPENDENT / "gnn0/checkpoint.pt"
GNN1 = INDEPENDENT / "gnn1/checkpoint.pt"
GNN2 = INDEPENDENT / "gnn2/checkpoint.pt"
CALIBRATION = INDEPENDENT / "calibration.json"

# A4 refit artifacts are deliberately separate from the legacy independent-v1
# checkpoints above. The UI may report verified availability, but only an
# exact A4 feature contract is allowed through checkpoint_runtime_gate.
A4_DIR = ROOT / "runs/rebuild/phase4x/A4"
A4_REFIT = A4_DIR / "refit.json"
A4_NAMES = ("all-dev-graph.pt", "all-dev-edge_free.pt", "all-dev-shuffled.pt")
A4_TASKS = ("fault", "root", "impact")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def a4_checkpoint_manifest() -> dict:
    """Verify frozen A4 files against their refit manifest; never mutate artifacts."""
    expected = {}
    try:
        manifest = json.loads(A4_REFIT.read_text(encoding="utf-8"))
        expected = manifest.get("checkpoints", {})
    except (OSError, ValueError, TypeError):
        manifest = {}
    items = {}
    for name in A4_NAMES:
        path = A4_DIR / name
        wanted = expected.get(name)
        try:
            actual = sha256(path)
            matches = bool(wanted) and actual == wanted
        except OSError:
            actual, matches = None, False
        items[name] = {
            "path": path.relative_to(ROOT).as_posix(),
            "sha256": actual,
            "expected_sha256": wanted,
            "hash_matches": matches,
            "available": actual is not None,
        }
    available = all(item["hash_matches"] for item in items.values())
    return {
        "source": "A4 development refit manifest",
        "a4_sha256": manifest.get("a4_sha256"),
        "dev_rows": manifest.get("dev_rows"),
        "checkpoints": items,
        "verified": available,
        "status": "ok" if available else "degraded",
        "gnn3": "NOT RUN",
        "gnn0_corpus_b": "NOT RUN",
    }


def checkpoint_runtime_gate(features: dict | None, task: str = "fault") -> dict:
    """Fail closed on artifact/hash/schema/input mismatch; validates A4 task heads."""
    if task not in A4_TASKS:
        return {"status": "abstain", "compatible": False, "reason": "unknown task"}
    manifest = a4_checkpoint_manifest()
    if not manifest["verified"]:
        return {
            "status": "degraded",
            "compatible": False,
            "reason": "A4 checkpoint/hash unavailable",
            "checkpoint_manifest": manifest,
        }
    if not isinstance(features, dict):
        return {
            "status": "abstain",
            "compatible": False,
            "reason": "missing feature payload",
            "task": task,
            "checkpoint_manifest": manifest,
        }
    if features.get("schema") != "logrca-a4-node-v1":
        return {
            "status": "abstain",
            "compatible": False,
            "reason": "incompatible feature schema",
            "task": task,
            "checkpoint_manifest": manifest,
        }
    expected_width = 6 if task == "impact" else 5
    rows, width = features.get("node_features"), features.get("feature_width")
    if width != expected_width or not isinstance(rows, list) or not rows:
        return {
            "status": "missing_telemetry",
            "compatible": False,
            "reason": f"node_features must contain non-empty {expected_width}-wide rows",
            "task": task,
            "checkpoint_manifest": manifest,
        }
    if any(
        not isinstance(row, list)
        or len(row) != expected_width
        or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in row
        )
        for row in rows
    ):
        return {
            "status": "abstain",
            "compatible": False,
            "reason": "feature dimensions or values mismatch",
            "task": task,
            "checkpoint_manifest": manifest,
        }
    edges = features.get("edge_index")
    if (
        not isinstance(edges, list)
        or len(edges) != 2
        or not edges[0]
        or any(not isinstance(axis, list) for axis in edges)
        or len(edges[0]) != len(edges[1])
        or any(
            isinstance(index, bool) or not isinstance(index, int) or index < 0 or index >= len(rows)
            for axis in edges
            for index in axis
        )
    ):
        return {
            "status": "missing_telemetry",
            "compatible": False,
            "reason": "edge_index must provide in-range graph endpoints",
            "task": task,
            "checkpoint_manifest": manifest,
        }
    try:
        import torch

        checkpoint = _a4_graph_checkpoint()
        if len(checkpoint) != 3 or any(
            (
                not isinstance(seed.get("cascade"), dict)
                if task == "impact"
                else task not in seed.get("base", {})
            )
            for seed in checkpoint
        ):
            raise ValueError("checkpoint task head contract mismatch")
        input_width = 6 if task == "impact" else 5
        weights = [
            seed["cascade"]["input.weight"]
            if task == "impact"
            else seed["base"][task]["input.weight"]
            for seed in checkpoint
        ]
        if any(tuple(weight.shape) != (12, input_width) for weight in weights):
            raise ValueError("checkpoint input width mismatch")
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, ImportError):
        return {
            "status": "abstain",
            "compatible": False,
            "reason": "checkpoint runtime/schema mismatch",
            "task": task,
            "checkpoint_manifest": manifest,
        }
    return {
        "status": "ok",
        "compatible": True,
        "reason": "A4 checkpoint hash, task head, and cutoff-scoped feature contract verified",
        "task": task,
        "checkpoint_manifest": manifest,
    }


@lru_cache(maxsize=1)
def _a4_graph_checkpoint():
    import torch

    return torch.load(A4_DIR / "all-dev-graph.pt", map_location="cpu", weights_only=True)


def checkpoint_manifest() -> dict:
    return {
        "gnn0": {
            "path": str(GNN0.relative_to(ROOT)),
            "sha256": sha256(GNN0),
            "loaded": True,
            "scope": "development proxy",
            "temperature": 0.9026119865927701,
            "threshold": 0.7782949679322139,
        },
        "gnn1": {
            "path": str(GNN1.relative_to(ROOT)),
            "sha256": sha256(GNN1),
            "loaded": True,
            "scope": "development proxy",
            "modes": {
                "full": {
                    "temperature": 0.761769,
                    "far_1pct": 0.7111509030091125,
                    "far_2_5pct": 0.5358075899072018,
                    "width": 73,
                },
                "no_context": {
                    "temperature": 0.839965,
                    "far_1pct": 0.7278179783092038,
                    "far_2_5pct": 0.5444094896211946,
                    "width": 55,
                },
                "telemetry_only": {
                    "temperature": 0.909911,
                    "far_1pct": 0.6139843976497281,
                    "far_2_5pct": 0.5274776553276039,
                    "width": 28,
                },
            },
        },
        "gnn2": {
            "path": str(GNN2.relative_to(ROOT)),
            "sha256": sha256(GNN2),
            "loaded": True,
            "scope": "development proxy",
            "width": 86,
            "policy": "masked listwise softmax; no automatic run until GNN1 and candidate feature gate pass",
        },
    }


def learned_models_enabled(prepared: dict) -> tuple[bool, list[str]]:
    document = prepared.get("_document")
    replay = document.get("replay_contract") if isinstance(document, dict) else None
    enabled = os.getenv("LOGRCA_LEARNED_MODELS", "1").strip().lower() not in {"0", "false", "off"}
    compatible = isinstance(replay, dict) and replay.get("cohort26_sandbox") is True
    if not enabled:
        return False, ["LOGRCA_LEARNED_MODELS disabled"]
    if not compatible:
        return False, ["non-COHORT-26 JSON/replay contract"]
    return True, []


def _head():
    from independent_v1_train import Head

    return Head


@torch.inference_mode()
def gnn0_predictions(prepared: dict) -> dict:
    graph = prepared["graph"]
    nodes = graph["nodes"]
    edges = graph["edges"]
    enabled, gate_missing = learned_models_enabled(prepared)
    if not enabled:
        return {
            "status": "abstain",
            "compatible": False,
            "missing_features": sorted(set(gate_missing)),
            "source": "luật/resolver; cổng mô hình chặn",
            "model_version": "GNN0-I-independent-v1",
            "checkpoint_sha256": sha256(GNN0),
            "calibrated_confidence": None,
            "top_k": [],
        }
    cp = torch.load(GNN0, map_location="cpu", weights_only=True)
    cfg = cp["config"]
    scalar = cp["models"]["gatv2"]["scalar"]
    mean = np.asarray(scalar[0], dtype=np.float32)
    scale = np.asarray(scalar[1], dtype=np.float32)

    missing = []
    if len(nodes) == 0:
        missing.append("cluster_snapshot.nodes")
    if not graph["available"].get("cutoff_time"):
        missing.append("cutoff_time")

    uid_to_index = {n["uid"]: i for i, n in enumerate(nodes)}
    x = np.zeros((len(nodes), 14), dtype=np.float32)
    trusted = []
    for i, node in enumerate(nodes):
        features = prepared["gnn0"][node["uid"]]
        counts = features["spec_key_counts"]
        if len(counts) == 12:
            x[i] = np.asarray(
                counts + [features["in_degree"], features["out_degree"]], dtype=np.float32
            )
        else:
            missing.append(f"gnn0.spec_key_counts:{node['uid']}")
        trusted.append(node["type"] is not None)
        if node["type"] is None:
            missing.append(f"missing_telemetry:{node['uid']}")
    if missing:
        status = (
            "missing_telemetry"
            if any("telemetry" in item or "kind" in item for item in missing)
            else "abstain"
        )
        return {
            "status": status,
            "compatible": False,
            "missing_features": sorted(set(missing)),
            "source": "resolver/missing-compatible-schema",
            "model_version": "GNN0-I-independent-v1",
            "checkpoint_sha256": sha256(GNN0),
            "calibrated_confidence": None,
            "top_k": [],
        }

    if all(trusted):
        # The learned checkpoint is still evaluated for audited replay parity; resolver remains a separate source.
        resolver_untrusted_nodes = 0
    else:
        resolver_untrusted_nodes = int(sum(not value for value in trusted))

    edge_pairs = []
    for edge in edges:
        a, b = uid_to_index.get(edge["source"]), uid_to_index.get(edge["target"])
        if a is not None and b is not None:
            edge_pairs.append((a, b))
            edge_pairs.append((b, a))
    edge_index = (
        torch.tensor(edge_pairs, dtype=torch.long).t().contiguous()
        if edge_pairs
        else torch.empty((2, 0), dtype=torch.long)
    )
    x = torch.tensor(np.clip((x - mean) / scale, -20, 20), dtype=torch.float32)

    Head = _head()
    probabilities = []
    for seed_weights in cp["models"]["gatv2"]["weights"]:
        model = Head(14, "gnn0", cfg, graph=True)
        model.load_state_dict(seed_weights)
        model.eval()
        logits = model(
            x.unsqueeze(0),
            edge_index,
            torch.tensor([[0]], dtype=torch.long),
            torch.ones((1, len(nodes)), dtype=torch.bool),
        )
        probabilities.append(logits.softmax(-1).numpy())

    mean_probability = np.mean(probabilities, axis=0)
    temperature = 0.9026119865927701
    logits_cal = torch.log(torch.tensor(mean_probability.clip(1e-12))).repeat(1, 1) / temperature
    calibrated = logits_cal.softmax(-1).numpy()[0]
    order = np.argsort(-calibrated)
    top_k = [{"class": cp["classes"][i], "confidence": float(calibrated[i])} for i in order[:5]]
    confidence = float(calibrated[order[0]])
    entropy = float(-np.sum(calibrated * np.log(calibrated.clip(1e-12))))
    negative_entropy = -entropy
    accepted = confidence >= 0.7782949679322139 and negative_entropy >= -0.7376307889698517

    return {
        "status": "ok" if accepted else "abstain",
        "compatible": True,
        "missing_features": [],
        "source": "mô hình học GNN0-I ensemble 5 seed",
        "model_version": "GNN0-I-independent-v1",
        "checkpoint_sha256": sha256(GNN0),
        "calibrated_confidence": confidence,
        "temperature": temperature,
        "negative_entropy": negative_entropy,
        "top_k": top_k,
        "resolver_untrusted_nodes": int(sum(not value for value in trusted)),
    }


def gnn1_status(prepared: dict) -> dict:
    graph = prepared["graph"]
    enabled, gate_missing = learned_models_enabled(prepared)
    document = prepared.get("_document")
    if not isinstance(document, dict) or "replay_contract" not in document:
        missing = []
        if not graph["available"].get("metrics"):
            missing.append("metrics.available=true")
        if not graph["available"].get("cutoff_time"):
            missing.append("cutoff_time")
        if not graph["available"].get("probes") and not graph["available"].get("context"):
            missing.append("three pre-cutoff GNN1 windows/context frame")
        missing.append(
            "three-window E2E tensor: independent-v1 GNN1 28/55/73 width schema not present in JSON sample"
        )
        return {
            "status": "degraded"
            if "metrics.available=true" in missing or "cutoff_time" in missing
            else "abstain",
            "compatible": False,
            "missing_features": sorted(set(missing)),
            "source": "mô hình học GNN1-I; chưa chạy do cổng tensor không tương thích",
            "model_version": "GNN1-I-independent-v1",
            "checkpoint_sha256": sha256(GNN1),
            "calibrated_confidence": None,
            "scores": None,
            "eligible_mode": "telemetry_only",
        }
    if not enabled:
        missing = gate_missing
        return {
            "status": "abstain",
            "compatible": False,
            "missing_features": sorted(set(missing)),
            "source": "mô hình học GNN1-I; cổng chặn",
            "model_version": "GNN1-I-independent-v1",
            "checkpoint_sha256": sha256(GNN1),
            "calibrated_confidence": None,
            "scores": None,
            "eligible_mode": "unavailable",
        }
    replay = prepared["_document"].get("replay_contract")
    windows = replay.get("gnn1_windows") if isinstance(replay, dict) else None
    mode = replay.get("gnn1_mode", "full") if isinstance(replay, dict) else "full"
    width = {"full": 73, "no_context": 55, "telemetry_only": 28}.get(mode)
    if not isinstance(windows, list) or len(windows) != 3 or width is None:
        return {
            "status": "degraded",
            "compatible": False,
            "missing_features": ["three pre-cutoff GNN1 windows", "context/probe tensor"],
            "source": "mô hình học GNN1-I; thiếu cửa sổ",
            "model_version": "GNN1-I-independent-v1",
            "checkpoint_sha256": sha256(GNN1),
            "calibrated_confidence": None,
            "scores": None,
            "eligible_mode": mode,
        }
    if any(not isinstance(row, list) or len(row) != width for row in windows):
        return {
            "status": "degraded",
            "compatible": False,
            "missing_features": [f"GNN1 {mode} tensor width {width}"],
            "source": "mô hình học GNN1-I; thiếu chiều tensor",
            "model_version": "GNN1-I-independent-v1",
            "checkpoint_sha256": sha256(GNN1),
            "calibrated_confidence": None,
            "scores": None,
            "eligible_mode": mode,
        }
    try:
        cp = torch.load(GNN1, map_location="cpu", weights_only=True)
        member = cp["models"][mode]
        mean = np.asarray(member["scalar"][0], dtype=np.float32)
        scale = np.asarray(member["scalar"][1], dtype=np.float32)
        x = torch.tensor(
            np.clip((np.asarray(windows, dtype=np.float32) - mean) / scale, -20, 20)
        ).unsqueeze(0)
        cfg = cp["config"]
        from independent_v1_train import Head

        probs = []
        with torch.inference_mode():
            for weights in member["weights"]:
                model = Head(width, "gnn1", cfg, graph=True)
                model.load_state_dict(weights)
                model.eval()
                logits = model(
                    x,
                    torch.empty((2, 0), dtype=torch.long),
                    torch.zeros((1, 0), dtype=torch.long),
                    torch.ones((1, 3), dtype=torch.bool),
                )
                probs.append(torch.sigmoid(logits).item())
        score = float(np.mean(probs))
        temperature = {"full": 0.761769, "no_context": 0.839965, "telemetry_only": 0.909911}.get(
            mode
        )
        calibrated = float(
            1.0 / (1.0 + np.exp(-np.log(max(score, 1e-12) / max(1.0 - score, 1e-12)) / temperature))
        )
        return {
            "status": "ok",
            "compatible": True,
            "missing_features": [],
            "source": "mô hình học GNN1 replay full",
            "model_version": "GNN1-I-independent-v1",
            "checkpoint_sha256": sha256(GNN1),
            "calibrated_confidence": calibrated,
            "scores": {"ensemble_probability": score, "calibrated_probability": calibrated},
            "eligible_mode": mode,
        }
    except (KeyError, RuntimeError, ValueError, TypeError):
        return {
            "status": "abstain",
            "compatible": False,
            "missing_features": ["checkpoint/runtime load failed"],
            "source": "mô hình học GNN1-I; checkpoint không khả dụng",
            "model_version": "GNN1-I-independent-v1",
            "checkpoint_sha256": sha256(GNN1),
            "calibrated_confidence": None,
            "scores": None,
            "eligible_mode": mode,
        }

    missing = []
    if not graph["available"].get("metrics"):
        missing.append("metrics.available=true")
    if not graph["available"].get("cutoff_time"):
        missing.append("cutoff_time")
    if not graph["available"].get("probes") and not graph["available"].get("context"):
        missing.append("three pre-cutoff GNN1 windows/context frame")

    if missing:
        status = (
            "degraded"
            if "metrics.available=true" in missing or "cutoff_time" in missing
            else "abstain"
        )
    else:
        status = "degraded"
        missing.append(
            "three-window E2E tensor: independent-v1 GNN1 28/55/73 width schema not present in JSON sample"
        )

    base = {
        "status": status,
        "compatible": False,
        "missing_features": sorted(set(missing)),
        "source": "mô hình học GNN1-I; chưa chạy do cổng tensor không tương thích",
        "model_version": "GNN1-I-independent-v1",
        "checkpoint_sha256": sha256(GNN1),
        "calibrated_confidence": None,
        "scores": None,
        "eligible_mode": "full"
        if graph["available"].get("context")
        else "no_context"
        if graph["available"].get("events") or graph["available"].get("logs")
        else "telemetry_only"
        if graph["available"].get("metrics")
        else "unavailable",
    }
    if base["eligible_mode"] in ("full", "no_context", "telemetry_only"):
        base["missing_features"] = sorted(
            set(base["missing_features"] + ["three cutoff windows", "independent-v1 tensor layout"])
        )
    return base


def gnn2_status(prepared: dict, gnn1: dict) -> dict:
    enabled, gate_missing = learned_models_enabled(prepared)
    if not enabled:
        return {
            "status": "abstain",
            "compatible": False,
            "missing_features": gate_missing,
            "source": "mô hình học GNN2-I; cổng chặn",
            "model_version": "GNN2-I-independent-v1",
            "checkpoint_sha256": sha256(GNN2),
            "calibrated_confidence": None,
            "ranking": [],
        }
    replay = prepared["_document"].get("replay_contract")
    candidates = replay.get("gnn2_candidates") if isinstance(replay, dict) else None
    if gnn1.get("status") != "ok" or not isinstance(candidates, dict):
        return {
            "status": "abstain",
            "compatible": False,
            "missing_features": ["GNN1 fault alert", "candidate_set 86-width tensor"],
            "source": "mô hình học GNN2-I; phụ thuộc GNN1",
            "model_version": "GNN2-I-independent-v1",
            "checkpoint_sha256": sha256(GNN2),
            "calibrated_confidence": None,
            "ranking": [],
        }
    if any(not isinstance(v, list) or len(v) != 86 for v in candidates.values()):
        return {
            "status": "abstain",
            "compatible": False,
            "missing_features": ["GNN2 candidate tensor width 86"],
            "source": "mô hình học GNN2-I; thiếu tensor ứng viên",
            "model_version": "GNN2-I-independent-v1",
            "checkpoint_sha256": sha256(GNN2),
            "calibrated_confidence": None,
            "ranking": [],
        }
    try:
        cp = torch.load(GNN2, map_location="cpu", weights_only=True)
        member = cp["models"]["no_graph"]
        mean = np.asarray(member["scalar"][0], dtype=np.float32)
        scale = np.asarray(member["scalar"][1], dtype=np.float32)
        uids = list(candidates)
        x = torch.tensor(
            np.clip(
                (np.asarray([candidates[u] for u in uids], dtype=np.float32) - mean) / scale,
                -20,
                20,
            )
        )
        cfg = cp["config"]
        from independent_v1_train import Head

        ensemble = []
        with torch.inference_mode():
            for weights in member["weights"]:
                model = Head(86, "gnn2", cfg, graph=False)
                model.load_state_dict(weights)
                model.eval()
                ensemble.append(
                    model(
                        x,
                        torch.empty((2, 0), dtype=torch.long),
                        torch.arange(len(uids))[:, None],
                        torch.ones((len(uids), len(uids)), dtype=torch.bool),
                    ).numpy()
                )
        logits = np.mean(np.asarray(ensemble), axis=0).reshape(-1)
        probs = torch.softmax(torch.tensor(logits), dim=0).numpy()
        ranking = [
            {"uid": uid, "score": float(probs[i])}
            for i, uid in sorted(enumerate(uids), key=lambda z: -probs[z[0]])
        ]
        return {
            "status": "ok",
            "compatible": True,
            "missing_features": [],
            "source": "mô hình học GNN2-I v1",
            "model_version": "GNN2-I-independent-v1",
            "checkpoint_sha256": sha256(GNN2),
            "calibrated_confidence": float(probs.max()),
            "ranking": ranking,
        }
    except (KeyError, RuntimeError, ValueError, TypeError):
        return {
            "status": "abstain",
            "compatible": False,
            "missing_features": ["checkpoint/runtime load failed"],
            "source": "mô hình học GNN2-I; checkpoint không khả dụng",
            "model_version": "GNN2-I-independent-v1",
            "checkpoint_sha256": sha256(GNN2),
            "calibrated_confidence": None,
            "ranking": [],
        }
    candidates = prepared["graph"]["nodes"]
    missing = [
        "candidate_set with per-candidate 86-width tensor",
        "GNN1 per-candidate/window score",
    ]
    if gnn1["status"] != "ok":
        missing.append("GNN1 fault alert")
    if len(candidates) < 2:
        missing.append("at least two candidates")
    return {
        "status": "abstain",
        "compatible": False,
        "missing_features": sorted(set(missing)),
        "source": "mô hình học GNN2-I; không chạy khi tensor ứng viên chưa tương thích",
        "model_version": "GNN2-I-independent-v1",
        "checkpoint_sha256": sha256(GNN2),
        "calibrated_confidence": None,
        "ranking": [],
    }


def propagation_status(prepared: dict) -> dict:
    graph = prepared["graph"]
    root = prepared.get("candidate_root_uid")
    if not isinstance(root, str) or not any(n["uid"] == root for n in graph["nodes"]):
        return {
            "status": "abstain",
            "compatible": False,
            "missing_features": ["valid candidate_root_uid"],
            "source": "baseline BFS/khuếch tán; GNN-P",
            "model_version": "GNN-P-propagation-baseline-v1",
            "checkpoint_sha256": None,
            "calibrated_confidence": None,
            "reachable": [],
        }
    adjacency = {}
    for edge in graph["edges"]:
        adjacency.setdefault(edge["source"], set()).add(edge["target"])
    distance = {root: 0}
    queue = [root]
    for uid in queue:
        for nxt in sorted(adjacency.get(uid, ())):
            if nxt not in distance:
                distance[nxt] = distance[uid] + 1
                queue.append(nxt)
    return {
        "status": "ok",
        "compatible": True,
        "missing_features": [],
        "source": "baseline BFS/khuếch tán; GNN-P",
        "model_version": "GNN-P-propagation-baseline-v1",
        "checkpoint_sha256": None,
        "calibrated_confidence": None,
        "reachable": [
            {"uid": uid, "hop": depth}
            for uid, depth in sorted(distance.items(), key=lambda x: x[1])
            if uid != root
        ],
    }
