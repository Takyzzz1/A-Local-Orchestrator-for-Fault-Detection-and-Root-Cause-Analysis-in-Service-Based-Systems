"""In-memory replay of checksum-verified, trace-linked DKG evidence."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from logrca.preprocessing.dkg_telemetry import validate_edge
from logrca.preprocessing.dkg_joint_topology import frame_graph
from logrca.preprocessing.dkg_runtime_history import runtime_frame
from logrca.preprocessing.evidence import verify_local_evidence_file


REPLAY_SPLITS = {"train", "validation", "development_only"}
TRAIN_VALIDATION_SPLITS = {"train", "validation"}


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return isinstance(value, float) and math.isfinite(value)


class DkgEvidenceGraph:
    """Replay exact trace edges and query one evidence group at a cutoff."""

    def __init__(self, evidence_root: Path) -> None:
        root = evidence_root.resolve(strict=True)
        if not root.is_dir():
            raise ValueError("Evidence root must be a directory")
        self._evidence_root = root
        self._nodes: dict[str, dict[str, Any]] = {}
        self._edges: dict[str, dict[str, Any]] = {}
        self._kubernetes: dict[tuple[str, str], dict[int | float, dict[str, Any]]] = {}

    def ingest_measured_runtime_snapshot(
        self,
        *,
        split: str,
        group_id: str,
        scenario: str,
        evidence_ref: Mapping[str, Any],
    ) -> dict[str, Any]:
        if split not in TRAIN_VALIDATION_SPLITS or not isinstance(group_id, str) or not group_id:
            raise ValueError("Runtime snapshot requires a development split")
        path = verify_local_evidence_file(self._evidence_root, evidence_ref)
        trace = json.loads(path.read_bytes())
        if (trace.get("split"), trace.get("group_id")) != (split, group_id):
            raise ValueError("Runtime evidence group or split mismatch")
        parts = evidence_ref["locator"].partition("#")[2].split("/")
        if (
            len(parts) != 4
            or parts[0]
            or parts[1] not in ("normal", "fault", "recovery")
            or parts[2] != "runtime_metrics"
            or not parts[3].isascii()
            or not parts[3].isdigit()
        ):
            raise ValueError("Invalid exact runtime measurement pointer")
        frame = runtime_frame(trace, scenario, parts[1], int(parts[3]))
        normalized = {
            "nodes": [
                {"entity_id": uid, "entity_class": cls, "split": split, "group_id": group_id}
                for uid, cls in sorted(frame["nodes"].items())
            ],
            "edges": [
                {
                    "source_entity_id": left,
                    "target_entity_id": right,
                    "relation_type": relation,
                    "classification": "runtime_observed",
                    "split": split,
                    "timestamp": frame["observed_at"],
                    "available_at": frame["available_at"],
                    "evidence_ref": {**evidence_ref, "kind": "measured_runtime_sample"},
                }
                for left, right, relation in frame["edges"]
            ],
        }
        self._store_kubernetes_frame(split, group_id, frame["available_at"], normalized)
        return frame

    def ingest_joint_kubernetes_snapshot(
        self,
        *,
        split: str,
        group_id: str,
        evidence_ref: Mapping[str, Any],
    ) -> None:
        """Resolve multi-resource relations from one checksum-verified observation."""
        if split not in TRAIN_VALIDATION_SPLITS or not isinstance(group_id, str) or not group_id:
            raise ValueError("Kubernetes snapshot requires a development split")
        path = verify_local_evidence_file(self._evidence_root, evidence_ref)
        trace = json.loads(path.read_bytes())
        if (trace.get("split"), trace.get("group_id")) != (split, group_id):
            raise ValueError("Kubernetes evidence group or split mismatch")
        _, _, pointer = evidence_ref["locator"].partition("#")
        parts = pointer.split("/")
        if (
            len(parts) != 5
            or parts[:2] != ["", "phases"]
            or parts[2] not in ("normal", "fault", "recovery")
            or parts[3] != "frames"
            or not parts[4].isascii()
            or not parts[4].isdigit()
        ):
            raise ValueError("Expected an exact /phases/<phase>/frames/<index> pointer")
        phase = trace["phases"][parts[2]]
        frame = phase["frames"][int(parts[4])]
        outcome = phase["confirmed"]
        if outcome["class"] in ("StatefulSet", "DaemonSet"):
            required = (outcome["uid"], *outcome["pods"])
        elif outcome["class"] in ("ConfigMap", "Secret"):
            required = (outcome["uid"], outcome["pod_uid"])
        elif outcome["class"] in ("Role", "RoleBinding"):
            required = tuple(outcome["entities"].values())
        elif outcome["class"] in ("StorageClass", "PersistentVolume"):
            required = (outcome["uid"], outcome["pvc_uid"], outcome["pod_uid"])
        else:
            required = (trace["deployment_uid"], trace["service_uid"], outcome["uid"])
        context = frame_graph(frame, group_id, required)
        normalized = {
            "nodes": [
                {"entity_id": uid, "entity_class": cls, "split": split, "group_id": group_id}
                for uid, cls in sorted(context["nodes"].items())
            ],
            "edges": [
                {
                    "source_entity_id": edge["source"],
                    "target_entity_id": edge["target"],
                    "relation_type": edge["relation"],
                    "classification": "runtime_observed",
                    "split": split,
                    "timestamp": frame["observed_at"],
                    "available_at": frame["available_at"],
                    "evidence_ref": {**evidence_ref, "kind": "kubernetes_sample"},
                }
                for edge in context["edges"]
            ],
        }
        self._store_kubernetes_frame(split, group_id, frame["available_at"], normalized)

    def ingest_kubernetes_snapshot(
        self,
        *,
        split: str,
        group_id: str,
        evidence_ref: Mapping[str, Any],
    ) -> None:
        """Read an exact observation from the controlled Kubernetes trace."""
        if split not in TRAIN_VALIDATION_SPLITS or not isinstance(group_id, str) or not group_id:
            raise ValueError("Kubernetes snapshot requires a development split")
        path = verify_local_evidence_file(self._evidence_root, evidence_ref)
        trace = json.loads(path.read_bytes())
        if (trace.get("split"), trace.get("group_id")) != (split, group_id):
            raise ValueError("Kubernetes evidence group or split mismatch")
        locator = evidence_ref["locator"]
        _, _, pointer = locator.partition("#")
        parts = pointer.split("/")
        if len(parts) != 4 or parts[:2] != ["", "samples"] or not parts[3].isdigit():
            raise ValueError("Expected an exact /samples/<phase>/<index> pointer")
        sample = trace["samples"][parts[2]][int(parts[3])]
        observed, available = sample["observed_at"], sample["available_at"]
        if not (
            _is_finite_number(observed) and _is_finite_number(available) and observed <= available
        ):
            raise ValueError("Invalid Kubernetes observation time")
        deployment, service = sample["deployment_uid"], sample["service_uid"]
        pods = {pod["uid"]: pod for pod in sample["pods"]}
        classes = {
            deployment: "Deployment",
            service: "KubernetesService",
            **dict.fromkeys(pods, "Pod"),
        }
        if len(classes) != len(sample["pods"]) + 2 or any(
            not isinstance(uid, str) or not uid for uid in classes
        ):
            raise ValueError("Ambiguous Kubernetes resource identity")
        ready = set(sample["ready_service_endpoint_pod_uids"])
        if not ready <= {
            uid for uid, pod in pods.items() if pod["ready"] and not pod["terminating"]
        }:
            raise ValueError("Ready endpoint does not resolve to a live observed Pod")
        reference = {**evidence_ref, "kind": "kubernetes_sample"}
        edges = [
            {"source_entity_id": deployment, "target_entity_id": uid, "relation_type": "OWNS_POD"}
            for uid in sorted(pods)
        ] + [
            {"source_entity_id": service, "target_entity_id": uid, "relation_type": "READY_BACKEND"}
            for uid in sorted(ready)
        ]
        frame = {
            "nodes": [
                {
                    "entity_id": uid,
                    "entity_class": entity_class,
                    "group_id": group_id,
                    "split": split,
                }
                for uid, entity_class in sorted(classes.items())
            ],
            "edges": [
                {
                    **edge,
                    "classification": "runtime_observed",
                    "split": split,
                    "timestamp": observed,
                    "available_at": available,
                    "evidence_ref": reference,
                }
                for edge in edges
            ],
        }
        self._store_kubernetes_frame(split, group_id, available, frame)

    def _store_kubernetes_frame(self, split, group_id, available, frame):
        timeline = self._kubernetes.setdefault((split, group_id), {})
        if timeline.setdefault(available, frame) != frame:
            raise ValueError("Conflicting Kubernetes snapshots at the same availability time")

    def register_node(self, node: Mapping[str, Any], split: str) -> bool:
        entity_id = node.get("entity_id")
        group_id = node.get("group_id")
        environment_scope = node.get("environment_scope")
        service_name = node.get("service_name")
        if not all(
            isinstance(value, str) and value
            for value in (
                entity_id,
                group_id,
                environment_scope,
                service_name,
            )
        ):
            raise ValueError("Node requires exact entity, group, scope, and service IDs")
        if (
            not isinstance(split, str)
            or split not in REPLAY_SPLITS
            or node.get("split", split) != split
        ):
            raise ValueError(
                "Only Train/Validation/development_only nodes with matching split are allowed"
            )
        valid_from, valid_to = node.get("valid_from"), node.get("valid_to")
        first_observed_at = node.get("first_observed_at")
        if valid_from is not None and not _is_finite_number(valid_from):
            raise ValueError("Node valid_from must be a finite timestamp")
        if valid_to is not None and not _is_finite_number(valid_to):
            raise ValueError("Node valid_to must be a finite timestamp")
        if first_observed_at is not None and not _is_finite_number(first_observed_at):
            raise ValueError("Node first_observed_at must be a finite timestamp")
        if valid_from is not None and valid_to is not None and valid_from > valid_to:
            raise ValueError("Node validity interval is inverted")

        normalized = copy.deepcopy(dict(node))
        normalized["split"] = split
        existing = self._nodes.get(entity_id)
        if existing is not None:
            if existing != normalized:
                raise ValueError(f"Conflicting node identity: {entity_id}")
            return False
        self._nodes[entity_id] = normalized
        return True

    def ingest_edge(self, edge: Mapping[str, Any]) -> bool:
        source_id = edge.get("source_entity_id")
        target_id = edge.get("target_entity_id")
        if (
            not isinstance(source_id, str)
            or not isinstance(target_id, str)
            or source_id not in self._nodes
            or target_id not in self._nodes
        ):
            raise ValueError("Both exact edge endpoints must be registered")
        source = self._nodes[source_id]
        target = self._nodes[target_id]
        if source["group_id"] != target["group_id"]:
            raise ValueError("Cross-group edges are not admitted")
        if edge.get("classification") != "runtime_observed":
            raise ValueError("Only directly observed runtime edges are admitted")
        if edge.get("split") != source["split"] or target["split"] != source["split"]:
            raise ValueError("Edge and endpoint splits must match")

        timestamp = edge.get("timestamp")
        window = edge.get("time_window")
        if not _is_finite_number(timestamp) or not isinstance(window, Mapping):
            raise ValueError("Runtime edge requires an exact timestamp and time window")
        if "available_at" in edge and (
            not _is_finite_number(edge["available_at"]) or edge["available_at"] < timestamp
        ):
            raise ValueError("Runtime edge availability cannot precede its event timestamp")
        start, end = window.get("start"), window.get("end")
        if (
            not _is_finite_number(start)
            or not _is_finite_number(end)
            or start > timestamp
            or timestamp > end
        ):
            raise ValueError("Runtime edge timestamp must lie inside its evidence window")

        evidence = edge.get("evidence_ref")
        if not isinstance(evidence, Mapping) or evidence.get("kind") != "trace_span":
            raise ValueError("Runtime replay currently requires trace-span evidence")
        if (
            evidence.get("source_service") != source["service_name"]
            or evidence.get("target_service") != target["service_name"]
        ):
            raise ValueError("Trace service pair does not match exact edge endpoints")
        self._verify_evidence_file(evidence)

        errors = validate_edge(
            edge,
            self._nodes,
            {entity_id: node["split"] for entity_id, node in self._nodes.items()},
        )
        if errors:
            raise ValueError(f"Invalid runtime edge: {', '.join(errors)}")

        canonical = json.dumps(edge, sort_keys=True, separators=(",", ":"))
        edge_id = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        if edge_id in self._edges:
            return False
        self._edges[edge_id] = copy.deepcopy(dict(edge))
        return True

    def snapshot(self, *, split: str, group_id: str, as_of: int | float) -> dict[str, Any]:
        if not isinstance(split, str) or split not in REPLAY_SPLITS:
            raise ValueError("Snapshot split must be Train, Validation, or development_only")
        if not isinstance(group_id, str) or not group_id:
            raise ValueError("Snapshot requires an exact group ID")
        if not _is_finite_number(as_of):
            raise ValueError("Snapshot cutoff must be a finite timestamp")

        timeline = self._kubernetes.get((split, group_id), {})
        latest = max((time for time in timeline if time < as_of), default=None)
        if latest is not None:
            frame = copy.deepcopy(timeline[latest])
            return {
                **frame,
                "split": split,
                "group_id": group_id,
                "as_of": as_of,
                "development_only": False,
                "split_allows_training": True,
                "message_passing_edges": len(frame["edges"]),
                "policy": "latest available topology observation; no causal verification",
            }

        nodes = {
            entity_id: node
            for entity_id, node in self._nodes.items()
            if node["split"] == split
            and node["group_id"] == group_id
            and (node.get("valid_from") is None or node["valid_from"] <= as_of)
            and (node.get("valid_to") is None or as_of <= node["valid_to"])
            and (node.get("first_observed_at") is None or node["first_observed_at"] <= as_of)
        }
        edges = [
            edge
            for edge in self._edges.values()
            if edge["split"] == split
            and edge["timestamp"] <= as_of
            and ("available_at" not in edge or edge["available_at"] < as_of)
            and edge["source_entity_id"] in nodes
            and edge["target_entity_id"] in nodes
        ]
        return {
            "split": split,
            "group_id": group_id,
            "as_of": as_of,
            "development_only": split == "development_only",
            "split_allows_training": split in TRAIN_VALIDATION_SPLITS,
            "nodes": [copy.deepcopy(nodes[key]) for key in sorted(nodes)],
            "edges": sorted(
                (copy.deepcopy(edge) for edge in edges),
                key=lambda edge: (
                    edge["timestamp"],
                    edge["source_entity_id"],
                    edge["target_entity_id"],
                    edge["evidence_ref"]["sha256"],
                ),
            ),
            "message_passing_edges": sum(
                edge["classification"] == "runtime_observed" for edge in edges
            ),
            "policy": (
                "exact trace-span runtime evidence only; no causal verification; "
                "development_only data is not trainable"
            ),
        }

    def _verify_evidence_file(self, evidence: Mapping[str, Any]) -> None:
        verify_local_evidence_file(self._evidence_root, evidence)
