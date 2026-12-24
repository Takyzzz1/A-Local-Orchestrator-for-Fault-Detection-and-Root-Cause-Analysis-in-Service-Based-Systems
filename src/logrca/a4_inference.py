"""Shared inference adapter for the frozen A4 GATv2 development refit."""

from __future__ import annotations

import hashlib
import math
import sys
from functools import lru_cache
from pathlib import Path
from threading import RLock
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

_LOAD_LOCK = RLock()


def _a4():
    import train_a4

    return train_a4


def _evidence_for(incident: dict, nodes: list[str]) -> dict[str, list[str]]:
    prefix = f"ev:a4:{incident['incident_id']}"
    node_ids = [f"{prefix}:node:{uid}" for uid in nodes]
    edge_ids = [f"{prefix}:edge:{index}" for index, _ in enumerate(incident["dependency_edges"])]
    phase_ids = []
    for phase, values in zip(("baseline", "symptoms"), _a4().phases(incident)):
        phase_ids.extend(f"{prefix}:probe:{phase}:{uid}" for uid in sorted(values))
    return {
        "all": sorted(set(node_ids + edge_ids + phase_ids)),
        "fault": sorted(set(node_ids + phase_ids)),
        "root": sorted(set(node_ids + edge_ids + phase_ids)),
        "impact": sorted(set(node_ids + edge_ids + phase_ids)),
    }


def _input_status(incident: Any) -> tuple[str, str | None]:
    if not isinstance(incident, dict):
        return "abstain", "incident must be an object"
    if incident.get("cohort") not in {"v4", "v5"}:
        return "abstain", "unsupported A4 cohort"
    candidates, downstream = incident.get("candidates"), incident.get("downstream")
    edges = incident.get("dependency_edges")
    if (
        not isinstance(candidates, list)
        or len(candidates) != 3
        or not all(isinstance(item, str) and item for item in candidates)
        or not isinstance(downstream, list)
        or len(downstream) != 4
        or not all(isinstance(item, str) and item for item in downstream)
        or not isinstance(edges, list)
        or not edges
    ):
        return (
            "missing_telemetry",
            "A4 requires three candidates, four downstream nodes, and observed dependency edges",
        )
    cutoff, graph_at = incident.get("prediction_cutoff"), incident.get("edges_available_at")
    if (
        isinstance(cutoff, bool)
        or not isinstance(cutoff, (int, float))
        or not math.isfinite(cutoff)
        or isinstance(graph_at, bool)
        or not isinstance(graph_at, (int, float))
        or not math.isfinite(graph_at)
    ):
        return "missing_telemetry", "prediction cutoff or graph availability timestamp is missing"
    if graph_at > cutoff:
        return "degraded", "dependency graph was not available by the prediction cutoff"
    try:
        phases = _a4().phases(incident)
    except (KeyError, TypeError, ValueError) as exc:
        return "abstain", f"A4 phase schema is incompatible: {exc}"
    if len(phases) != 2 or any(not isinstance(phase, dict) for phase in phases):
        return "missing_telemetry", "A4 requires baseline and symptom phase maps"
    if not all(phase for phase in phases):
        return "missing_telemetry", "A4 requires observed probe telemetry in both phases"
    return "ok", None


def prepare_a4_incident(incident: dict) -> dict:
    """Build exact A4 model features using train_a4.frame and train_a4.phases."""
    status, reason = _input_status(incident)
    if status != "ok":
        return {"status": status, "reason": reason, "incident": incident}
    try:
        train_a4 = _a4()
        # frame() also materializes target tensors. Neutral labels satisfy that
        # return contract; they do not enter node_features or model inference.
        feature_row = dict(incident)
        feature_row["root_uid"] = incident["candidates"][0]
        feature_row["impact_by_uid"] = {uid: 0 for uid in incident["downstream"]}
        packed, _ = train_a4.frame([feature_row], "graph")
        frames, slots, _ = packed
        relays = sorted(
            {
                uid
                for edge in incident["dependency_edges"]
                for uid in (edge["source"], edge["target"])
            }
            - set(incident["candidates"])
            - set(incident["downstream"])
        )
        nodes = incident["candidates"] + incident["downstream"] + relays
        feature_rows = frames[0].node_features.tolist()
        edge_index = frames[0].edge_index.tolist()
        from logrca.app_wiring import checkpoint_runtime_gate

        base_features = {
            "schema": "logrca-a4-node-v1",
            "node_features": feature_rows,
            "feature_width": 5,
            "edge_index": edge_index,
        }
        for task in ("fault", "root"):
            gate = checkpoint_runtime_gate(base_features, task)
            if gate["status"] != "ok":
                return {
                    "status": gate["status"],
                    "reason": gate["reason"],
                    "incident": incident,
                    "gate": gate,
                }
        return {
            "status": "ok",
            "reason": None,
            "incident": incident,
            "feature_row": feature_row,
            "packed": packed,
            "nodes": nodes,
            "feature_rows": feature_rows,
            "edge_index": edge_index,
            "evidence_ids": _evidence_for(incident, nodes),
        }
    except (KeyError, TypeError, ValueError, ImportError, OSError) as exc:
        return {
            "status": "abstain",
            "reason": f"A4 feature construction failed: {exc}",
            "incident": incident,
        }


@lru_cache(maxsize=1)
def _inference_bundle():
    with _LOAD_LOCK:
        from logrca.app_wiring import A4_DIR, _a4_graph_checkpoint, a4_checkpoint_manifest

        manifest = a4_checkpoint_manifest()
        if not manifest.get("verified"):
            raise RuntimeError("A4 checkpoint SHA-256 verification failed")
        train_a4 = _a4()
        _, policy_sha = train_a4.policy()
        if policy_sha != manifest.get("a4_sha256"):
            raise RuntimeError("A4 checkpoint and locked feature-policy hashes differ")
        refit = manifest["checkpoints"]["all-dev-graph.pt"]
        digest = hashlib.sha256((A4_DIR / "all-dev-graph.pt").read_bytes()).hexdigest()
        if digest != refit["expected_sha256"]:
            raise RuntimeError("A4 graph checkpoint changed after manifest verification")
        payload = _a4_graph_checkpoint()
        return train_a4.decode(payload), digest, policy_sha


def _trivial_rule(incident: dict, nodes: list[str]) -> dict:
    """Reproduce the A4 direct-neighbour probe rule for display beside GATv2."""
    train_a4 = _a4()
    candidates, downstream = incident["candidates"], incident["downstream"]
    symptom = train_a4.phases(incident)[1]
    degraded = {uid for uid, value in symptom.items() if value and uid in downstream}
    edges = [(edge["source"], edge["target"]) for edge in incident["dependency_edges"]]
    matches = [
        {target for source, target in edges if source == candidate} == degraded
        for candidate in candidates
    ]
    best = max(matches)
    winners = [index for index, match in enumerate(matches) if match == best]
    root_index = winners[0] if len(winners) == 1 else None
    root_uid = candidates[root_index] if root_index is not None and best else None
    impact = {uid: 0 for uid in downstream}
    if root_uid is not None:
        reachable = train_a4.reachable(edges, root_uid)
        impact = {uid: int(uid in reachable) for uid in downstream}
    return {
        "root_scores": {uid: int(score) for uid, score in zip(candidates, matches)},
        "root_uid": root_uid,
        "impact_per_node": impact,
        "fault_by_phase": [
            int(any(value for uid, value in phase.items() if uid in downstream))
            for phase in train_a4.phases(incident)
        ],
    }


def predict_prepared_a4(prepared: dict) -> dict:
    """Return the P0 fault/root and cascade impact outputs for one A4 incident."""
    if prepared.get("status") != "ok":
        return {
            "status": prepared.get("status", "abstain"),
            "reason": prepared.get("reason"),
            "evidence_ids": [],
            "fault_logit": None,
            "root_ranking": [],
            "impact_per_node": [],
        }
    incident = prepared["incident"]
    train_a4 = _a4()
    try:
        bundle, checkpoint_sha, policy_sha = _inference_bundle()
        import torch
        from logrca.app_wiring import checkpoint_runtime_gate

        packed = prepared["packed"]
        fault_seed_outputs, root_seed_outputs = [], []
        with torch.inference_mode():
            for state in bundle:
                fault_seed_outputs.append(
                    train_a4.output(state[0]["fault"], packed, ("fault",))["fault"][0]
                )
                root_seed_outputs.append(
                    train_a4.output(state[0]["root"], packed, ("root",))["root"][0]
                )
        fault_logits = torch.stack(fault_seed_outputs).mean(0).detach().cpu().tolist()
        root_scores = torch.stack(root_seed_outputs).mean(0).detach().cpu().tolist()
        winners = [index for index, value in enumerate(root_scores) if value == max(root_scores)]
        root_index = winners[0] if len(winners) == 1 else -1
        cascade_packed, _ = train_a4.frame([prepared["feature_row"]], "graph", roots=[root_index])
        cascade_rows = cascade_packed[0][0].node_features.tolist()
        impact_gate = checkpoint_runtime_gate(
            {
                "schema": "logrca-a4-node-v1",
                "node_features": cascade_rows,
                "feature_width": 6,
                "edge_index": prepared["edge_index"],
            },
            "impact",
        )
        if impact_gate["status"] != "ok":
            return {
                "status": impact_gate["status"],
                "reason": impact_gate["reason"],
                "evidence_ids": prepared["evidence_ids"]["all"],
                "fault_logit": None,
                "root_ranking": [],
                "impact_per_node": [],
                "checkpoint_sha256": checkpoint_sha,
            }
        impact_seed_outputs = []
        with torch.inference_mode():
            for state in bundle:
                impact_seed_outputs.append(
                    train_a4.output(state[3], cascade_packed, ("impact",))["impact"][0]
                )
        impact_logits = torch.stack(impact_seed_outputs).mean(0).detach().cpu().tolist()
        candidates, downstream = incident["candidates"], incident["downstream"]
        ranking = sorted(
            ({"uid": uid, "score": float(score)} for uid, score in zip(candidates, root_scores)),
            key=lambda item: item["score"],
            reverse=True,
        )
        predicted_root = candidates[root_index] if root_index >= 0 else None
        fault_phase = {"baseline": float(fault_logits[0]), "symptoms": float(fault_logits[1])}
        fault_score = 1.0 / (1.0 + math.exp(-max(-80.0, min(80.0, fault_logits[1]))))
        impact = [
            {
                "uid": uid,
                "logit": float(value),
                "score": 1.0 / (1.0 + math.exp(-max(-80.0, min(80.0, value)))),
            }
            for uid, value in zip(downstream, impact_logits)
        ]
        status = "ok" if predicted_root is not None else "degraded"
        reason = (
            None
            if predicted_root is not None
            else "P0 root scores tie; cascade uses the A4 all-zero root indicator."
        )
        trivial = _trivial_rule(incident, prepared["nodes"])
        return {
            "status": status,
            "reason": reason,
            "cohort": incident["cohort"],
            "data_tier": "v4 simpler" if incident["cohort"] == "v4" else "v5 harder",
            "fault_logit": fault_phase["symptoms"],
            "fault_score": fault_score,
            "fault_by_phase": fault_phase,
            "root_uid": predicted_root,
            "root_ranking": ranking,
            "impact_per_node": impact,
            "trivial_rule": trivial,
            "evidence_ids": prepared["evidence_ids"],
            "checkpoint_sha256": checkpoint_sha,
            "a4_policy_sha256": policy_sha,
            "calibrated": False,
        }
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, ImportError, IndexError) as exc:
        return {
            "status": "abstain",
            "reason": f"A4 inference failed: {exc}",
            "evidence_ids": prepared["evidence_ids"]["all"],
            "fault_logit": None,
            "root_ranking": [],
            "impact_per_node": [],
        }


def predict_a4_incident(incident: dict) -> dict:
    """Prepare and infer a single development or T3-evaluated A4 incident."""
    prepared = prepare_a4_incident(incident)
    return predict_prepared_a4(prepared)
