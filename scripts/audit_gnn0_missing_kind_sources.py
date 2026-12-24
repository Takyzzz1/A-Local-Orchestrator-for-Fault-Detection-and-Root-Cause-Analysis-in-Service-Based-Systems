"""Inspect cutoff-safe source locators for histories missing an exact object kind."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from evaluate_gnn0_source_kind_fallback import exact_kinds
from train_gnn0_dkg_structural_adapter import load_shapes, pointer_get

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "results/gnn012-common-dkg-26-v1"
RESOURCES = {
    "pods": "Pod", "deployments": "Deployment", "statefulsets": "StatefulSet",
    "daemonsets": "DaemonSet", "jobs": "Job", "cronjobs": "CronJob",
    "horizontalpodautoscalers": "HorizontalPodAutoscaler", "networkpolicies": "NetworkPolicy",
    "ingresses": "Ingress", "gateways": "Gateway", "httproutes": "Route", "routes": "Route",
    "services": "KubernetesService", "configmaps": "ConfigMap", "secrets": "Secret",
    "serviceaccounts": "ServiceAccount", "roles": "Role", "rolebindings": "RoleBinding",
    "persistentvolumeclaims": "PersistentVolumeClaim", "persistentvolumes": "PersistentVolume",
    "storageclasses": "StorageClass", "certificates": "Certificate", "applications": "Application",
    "tasks": "Task", "containers": "Container", "volumes": "Volume",
}
EMBEDDED_PATHS = {"volumes": "Volume", "containers": "Container",
                  "initcontainers": "Container", "ephemeralcontainers": "Container"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_DATASET / "runs/gnn0-missing-kind-source-audit-v2.json")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Immutable output exists: {args.output}")
    rows, report = load_shapes(args.dataset)
    kinds = exact_kinds(rows, args.dataset, report)
    results = args.dataset.parent.parent
    results_root = (ROOT / "results").resolve()
    traces = {}
    counts = Counter()
    segment_counts = Counter()
    class_counts = Counter()
    examples = []
    for row, kind in zip(rows, kinds):
        if kind is not None:
            continue
        counts["missing_kind_rows"] += 1
        class_counts[row["target_entity_class"]] += 1
        key = (row["source_bundle"], row["source_file"])
        if key not in traces:
            traces[key] = json.loads((results_root / key[0] / key[1]).read_text(encoding="utf-8"))
        trace = traces[key]
        evidence = []
        for window in row["windows"]:
            frame = pointer_get(trace, window["source_pointer"])
            objects = frame.get("objects", []) if isinstance(frame, dict) else []
            matches = [o for o in objects if isinstance(o, dict) and o.get("uid") == row["target_entity_id"]]
            if matches:
                counts["exact_uid_object_present_without_kind"] += 1
                counts["object_has_spec_without_kind"] += int(isinstance(matches[0].get("spec"), dict))
                if not evidence:
                    evidence.append({"object_keys": sorted(matches[0]), "spec_keys": sorted(matches[0].get("spec", {})) if isinstance(matches[0].get("spec"), dict) else []})
            telemetry = window.get("telemetry_by_entity", {}).get(row["target_entity_id"])
            locator = telemetry.get("source_locator") if isinstance(telemetry, dict) else None
            if locator:
                counts["has_source_locator"] += 1
                resource_path, _, fragment = locator.partition("#")
                fragment_segments = [part.lower() for part in fragment.split("/") if part]
                embedded_hits = {EMBEDDED_PATHS[s] for s in fragment_segments if s in EMBEDDED_PATHS}
                path_segments = [part.lower() for part in resource_path.split("/") if part]
                resource_hits = {RESOURCES[s] for s in path_segments if s in RESOURCES}
                hits = embedded_hits or resource_hits
                if len(hits) == 1:
                    mapped = next(iter(hits))
                    segment_counts[f"{mapped} -> {row['target_entity_class']}"] += 1
                    counts["locator_type_matches_label"] += int(mapped == row["target_entity_class"])
                    counts["locator_type_conflicts_label"] += int(mapped != row["target_entity_class"])
                elif len(hits) > 1:
                    counts["ambiguous_resource_path"] += 1
                else:
                    counts["unmapped_resource_path"] += 1
                if not evidence:
                    evidence.append({"source_locator": locator})
        if evidence and len(examples) < 20:
            examples.append({"split": row["split"], "class": row["target_entity_class"],
                             "group_id": row["group_id"], "evidence": evidence[0]})
    result = {"artifact": "GNN0 missing-kind source evidence audit",
              "status": "diagnostic_not_model_accuracy", "history_sha256": report["history_sha256"],
              "counts": dict(counts), "missing_kind_rows_by_class": dict(class_counts),
              "resource_path_mappings": dict(segment_counts), "examples": examples,
              "policy": "Resource-path mapping is accepted only as a deterministic source resolver after exact source provenance review; it is not a model feature or learned accuracy."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "counts": result["counts"],
                      "resource_path_mappings": result["resource_path_mappings"]}, indent=2))


if __name__ == "__main__":
    main()
