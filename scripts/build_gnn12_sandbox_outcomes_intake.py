"""Build development-only candidates from local outcome evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from collect_gnn12_propagation_sandbox import PROTOCOL


def job_candidates(row):
    if row["review_status"] != "pending_independent_review":
        raise ValueError("Expected unreviewed observations")
    features = []
    roots = []
    group = row["group_id"]
    cron = "cronjob_uid" in row["normal"]
    if cron != ("cronjob_uid" in row["fault"]):
        raise ValueError("Inconsistent CronJob owner evidence")
    for state, condition, exit_code in (("normal", "Complete", 0), ("fault", "Failed", 42)):
        sample = row[state]
        if (
            sample["terminal_condition"] != condition
            or sample["expected_exit"] != exit_code
            or sample["termination"]["exitCode"] != exit_code
            or not sample["started_at"] < sample["observed_at"] <= sample["available_at"] < sample["prediction_time"]
        ):
            raise ValueError("Inconsistent terminal evidence or feature cutoff")
        candidates = [
            {"entity_id": sample["job_uid"], "entity_class": "Job"},
            {"entity_id": sample["container_id"], "entity_class": "Container"},
            {"entity_id": sample["pod_uid"], "entity_class": "Pod"},
        ]
        if cron:
            candidates.append({"entity_id": sample["cronjob_uid"], "entity_class": "CronJob"})
        if len({item["entity_id"] for item in candidates}) != len(candidates) or not all(item["entity_id"] for item in candidates):
            raise ValueError("Invalid exact source identities")
        shared = {
            "group_id": group, "split": row["split"], "incident_id": f"{group}:{state}",
            "prediction_time": sample["prediction_time"], "review_status": row["review_status"],
            "window_evidence_pointer": f"/{state}",
        }
        for entry in candidates:
            if entry["entity_class"] == "Pod":
                continue
            features.append({**shared, **entry, "candidate_label": state})
        if state == "fault":
            roots.append({
                **shared, "candidate_entities": candidates,
                "candidate_root_id": sample["container_id"],
                "candidate_affected_ids": [sample["job_uid"], *([sample["cronjob_uid"]] if cron else [])],
                "candidate_dependency_path": [sample["container_id"], sample["pod_uid"], sample["job_uid"],
                                              *([sample["cronjob_uid"]] if cron else [])],
                "dependency_available_at": sample["available_at"],
            })
    return features, roots


def access_candidates(row, expected_classes=("Role", "RoleBinding")):
    if row["review_status"] != "pending_independent_review":
        raise ValueError("Expected unreviewed observations")
    features, roots = [], []
    group = row["group_id"]
    root_classes = [trace["root_class"] for trace in row["traces"]]
    if tuple(root_classes) != expected_classes:
        raise ValueError("Expected one access loss per root class")
    identities = row["traces"][0]["normal"]["entities"]
    if set(identities) != {"Role", "RoleBinding", "ServiceAccount"} or len(set(identities.values())) != 3:
        raise ValueError("Expected three distinct exact access identities")
    last = 0
    for index, trace in enumerate(row["traces"]):
        root_class = trace["root_class"]
        expected_field = {"Role": "rules", "RoleBinding": "subjects"}[root_class]
        root_uid = identities[root_class]
        injection, restore = trace["injection"], trace["restore"]
        normal, fault, recovery = (trace[state] for state in ("normal", "fault", "recovery"))
        if (
            injection["target_uid"] != root_uid or restore["target_uid"] != root_uid
            or injection["patch"] != {expected_field: []}
            or not restore["patch"].get(expected_field)
            or not (last < normal["observed_at"] < normal["prediction_time"]
                    < injection["started_at"] <= injection["finished_at"]
                    < fault["observed_at"] < fault["prediction_time"]
                    < restore["started_at"] <= restore["finished_at"]
                    < recovery["observed_at"] < recovery["prediction_time"])
        ):
            raise ValueError("Invalid access change identity or time ordering")
        last = recovery["prediction_time"]
        for state in ("normal", "fault", "recovery"):
            sample = trace[state]
            if (
                sample["entities"] != identities
                or sample["expected_permission_observed"] is not (state != "fault")
                or not sample["observed_at"] <= sample["available_at"] < sample["prediction_time"]
            ):
                raise ValueError("Access result, identity or cutoff disagrees with the evidence")
            shared = {
                "group_id": group, "split": row["split"], "incident_id": f"{group}:{root_class}",
                "prediction_time": sample["prediction_time"], "review_status": row["review_status"],
                "window_evidence_pointer": f"/traces/{index}/{state}",
            }
            for entity_class in (root_class, "ServiceAccount"):
                features.append({
                    **shared, "entity_id": identities[entity_class], "entity_class": entity_class,
                    "candidate_label": "fault" if state == "fault" else "normal",
                })
            if state == "fault":
                roots.append({
                    **shared,
                    "candidate_entities": [{"entity_id": uid, "entity_class": cls}
                                           for cls, uid in identities.items()],
                    "candidate_root_id": root_uid, "candidate_affected_ids": [identities["ServiceAccount"]],
                    "candidate_dependency_path": [identities[cls] for cls in ("Role", "RoleBinding", "ServiceAccount")][
                        int(root_class == "RoleBinding"):
                    ],
                    "dependency_available_at": sample["available_at"],
                })
    return features, roots


def config_candidates(row, expected_classes=("ConfigMap", "Secret")):
    if row["review_status"] != "pending_independent_review":
        raise ValueError("Expected unreviewed observations")
    features, roots = [], []
    group = row["group_id"]
    if tuple(trace["root_class"] for trace in row["traces"]) != expected_classes:
        raise ValueError("Expected one missing-key trace per config class")
    for index, trace in enumerate(row["traces"]):
        normal, fault, recovery = (trace[state] for state in ("normal", "fault", "recovery"))
        config_uid = normal["config_uid"]
        root_class = trace["root_class"]
        injection, restore = trace["injection"], trace["restore"]
        if (
            injection["target_uid"] != config_uid or restore["target_uid"] != config_uid
            or not (normal["prediction_time"] < injection["started_at"] <= injection["finished_at"]
                    < fault["observed_at"] < fault["prediction_time"]
                    < restore["started_at"] <= restore["finished_at"]
                    < recovery["observed_at"] < recovery["prediction_time"])
            or not (normal["pod_uid"] != fault["pod_uid"] == recovery["pod_uid"])
        ):
            raise ValueError("Config change, consumer identity or intervention ordering failed")
        for state in ("normal", "fault", "recovery"):
            sample = trace[state]
            healthy = state != "fault"
            if (
                sample["config_uid"] != config_uid or sample["key_present"] is not healthy
                or sample["pod_ready"] is not healthy
                or sample["waiting_reason"] != (None if healthy else "CreateContainerConfigError")
                or not sample["observed_at"] <= sample["available_at"] < sample["prediction_time"]
            ):
                raise ValueError("Config key and consumer evidence do not agree at cutoff")
            shared = {
                "group_id": group, "split": row["split"], "incident_id": f"{group}:{root_class}",
                "prediction_time": sample["prediction_time"], "review_status": row["review_status"],
                "window_evidence_pointer": f"/traces/{index}/{state}",
            }
            features.append({
                **shared, "entity_id": config_uid, "entity_class": root_class,
                "candidate_label": "normal" if healthy else "fault",
            })
            if state == "fault":
                roots.append({
                    **shared, "candidate_root_id": config_uid, "candidate_affected_ids": [sample["pod_uid"]],
                    "candidate_entities": [
                        {"entity_id": config_uid, "entity_class": root_class},
                        {"entity_id": sample["pod_uid"], "entity_class": "Pod"},
                    ],
                    "candidate_dependency_path": [config_uid, sample["pod_uid"]],
                    "dependency_available_at": sample["available_at"],
                })
    return features, roots


def controller_candidates(row):
    if row["review_status"] != "pending_independent_review":
        raise ValueError("Expected unreviewed observations")
    normal, fault, recovery = (row[state] for state in ("normal", "fault", "recovery"))
    uid, cls = normal["uid"], normal["class"]
    injection, restore = row["injection"], row["restore"]
    if (
        cls not in ("DaemonSet", "StatefulSet") or not uid
        or injection["target_uid"] != uid or restore["target_uid"] != uid
        or not (normal["prediction_time"] < injection["started_at"] <= injection["finished_at"]
                < fault["observed_at"] < fault["prediction_time"]
                < restore["started_at"] <= restore["finished_at"]
                < recovery["observed_at"] < recovery["prediction_time"])
    ):
        raise ValueError("Invalid controller identity or timing")
    rows = []
    for state in ("normal", "fault", "recovery"):
        sample = row[state]
        count = int(state != "fault")
        if (
            sample["uid"] != uid or sample["class"] != cls
            or sample["observed_ready_count"] != count
            or len(sample["pods"]) != count or set(sample["pods"]) != set(sample["ready_pods"])
            or not sample["observed_at"] <= sample["available_at"] < sample["prediction_time"]
        ):
            raise ValueError("Controller and owned Pod evidence disagree")
        rows.append({
            "group_id": row["group_id"], "split": row["split"], "incident_id": row["group_id"],
            "entity_id": uid, "entity_class": cls,
            "candidate_label": "normal" if count else "fault",
            "prediction_time": sample["prediction_time"],
            "review_status": row["review_status"], "window_evidence_pointer": f"/{state}",
        })
    return rows, []


def namespace_candidates(row):
    if row["review_status"] != "pending_independent_review":
        raise ValueError("Expected unreviewed observations")
    normal, fault, recovery = (row[state] for state in ("normal", "fault", "recovery"))
    namespace_uid, quota_uid = normal["namespace_uid"], normal["quota_uid"]
    injection, restore = row["injection"], row["restore"]
    if (
        not namespace_uid or not quota_uid or namespace_uid == quota_uid
        or injection["target_uid"] != quota_uid or restore["target_uid"] != quota_uid
        or not (normal["prediction_time"] < injection["started_at"] <= injection["finished_at"]
                < fault["observed_at"] < fault["prediction_time"]
                < restore["started_at"] <= restore["finished_at"]
                < recovery["observed_at"] < recovery["prediction_time"])
    ):
        raise ValueError("Invalid Namespace quota identity or timing")
    rows = []
    for state in ("normal", "fault", "recovery"):
        sample = row[state]
        admitted = state != "fault"
        if (
            (sample["namespace_uid"], sample["quota_uid"]) != (namespace_uid, quota_uid)
            or sample["create_admitted"] is not admitted
            or sample["hard_configmap_limit"] != (10 if admitted else 0)
            or not sample["observed_at"] <= sample["available_at"] < sample["prediction_time"]
        ):
            raise ValueError("Namespace admission evidence disagrees with cutoff or quota")
        rows.append({
            "group_id": row["group_id"], "split": row["split"], "incident_id": row["group_id"],
            "entity_id": namespace_uid, "entity_class": "Namespace",
            "candidate_label": "normal" if admitted else "fault",
            "prediction_time": sample["prediction_time"],
            "review_status": row["review_status"], "window_evidence_pointer": f"/{state}",
        })
    return rows, []


def storage_candidates(row):
    if row["review_status"] != "pending_independent_review":
        raise ValueError("Expected unreviewed observations")
    features, roots = [], []
    for state in ("normal", "fault"):
        sample = row[state]
        healthy = state == "normal"
        if (
            sample["claim_storage_class"] != sample["storage_class"]
            or sample["pvc_phase"] != ("Bound" if healthy else "Pending")
            or sample["pod_phase"] != ("Succeeded" if healthy else "Pending")
            or not sample["observed_at"] <= sample["available_at"] < sample["prediction_time"]
            or (not healthy and not any(
                event["reason"] == "ExternalProvisioning" and sample["provisioner"] in event["message"]
                for event in sample["events"]
            ))
        ):
            raise ValueError("Missing storage relationship, provisioning evidence or safe cutoff")
        entities = [
            {"entity_id": sample["storage_class_uid"], "entity_class": "StorageClass"},
            {"entity_id": sample["pvc_uid"], "entity_class": "PersistentVolumeClaim"},
            {"entity_id": sample["pod_uid"], "entity_class": "Pod"},
        ]
        shared = {
            "group_id": row["group_id"], "split": row["split"],
            "incident_id": f"{row['group_id']}:{state}",
            "prediction_time": sample["prediction_time"], "review_status": row["review_status"],
            "window_evidence_pointer": f"/{state}",
        }
        for entry in entities[:2]:
            features.append({**shared, **entry, "candidate_label": state})
        if not healthy:
            roots.append({
                **shared, "candidate_entities": entities, "candidate_root_id": sample["storage_class_uid"],
                "candidate_affected_ids": [sample["pvc_uid"]],
                "candidate_dependency_path": [entry["entity_id"] for entry in entities],
                "dependency_available_at": sample["available_at"],
            })
    return features, roots


def mount_candidates(row):
    if row["review_status"] != "pending_independent_review":
        raise ValueError("Expected unreviewed observations")
    features, roots = [], []
    for state in ("normal", "fault"):
        sample = row[state]
        healthy = state == "normal"
        if (
            sample["claim_volume_name"] != sample["pv_name"] or sample["mount_name"] != "fixture"
            or sample["pod_phase"] != ("Succeeded" if healthy else "Pending")
            or bool(sample["failed_mounts"]) == healthy
            or any(sample["host_path"] not in message for message in sample["failed_mounts"])
            or not sample["observed_at"] <= sample["available_at"] < sample["prediction_time"]
        ):
            raise ValueError("Mount lineage, workload outcome or cutoff disagrees")
        volume_id = f"{sample['pod_uid']}#/spec/volumes/0"
        objects = [
            {"entity_id": sample["pv_uid"], "entity_class": "PersistentVolume"},
            {"entity_id": volume_id, "entity_class": "Volume"},
            {"entity_id": sample["pvc_uid"], "entity_class": "PersistentVolumeClaim"},
            {"entity_id": sample["pod_uid"], "entity_class": "Pod"},
        ]
        shared = {
            "group_id": row["group_id"], "split": row["split"], "incident_id": f"{row['group_id']}:{state}",
            "prediction_time": sample["prediction_time"], "review_status": row["review_status"],
            "window_evidence_pointer": f"/{state}",
        }
        for entry in objects[:2]:
            features.append({**shared, **entry, "candidate_label": state})
        if not healthy:
            roots.append({
                **shared, "candidate_entities": objects,
                "candidate_root_id": sample["pv_uid"], "candidate_affected_ids": [volume_id],
                "candidate_dependency_path": [sample["pv_uid"], sample["pvc_uid"], volume_id],
                "dependency_available_at": sample["available_at"],
            })
    return features, roots


def tls_candidates(row):
    if row["review_status"] != "pending_independent_review":
        raise ValueError("Expected unreviewed observations")
    features, roots = [], []
    for state in ("normal", "fault", "recovery"):
        item = row[state]
        healthy = state != "fault"
        if (
            item["configured_fingerprint"] != item["observed_peer_fingerprint"]
            or item["certificate_entity_id"] != f"{row['group_id']}/certificate/{item['observed_peer_fingerprint']}"
            or item["application_entity_id"] != row["normal"]["application_entity_id"]
            or (item["certificate_dns_name"] == item["requested_dns_name"]) is not healthy
            or (item["http_status"], item["response_body"], item["tls_verify_code"])
                != ((200, "healthy", None) if healthy else (None, None, 62))
            or not item["observed_at"] <= item["task_started_at"] <= item["available_at"] < item["prediction_time"]
        ):
            raise ValueError("TLS peer, verified request or timestamp evidence disagrees")
        objects = [
            {"entity_id": item["certificate_entity_id"], "entity_class": "Certificate"},
            {"entity_id": item["application_entity_id"], "entity_class": "Application"},
            {"entity_id": item["task_entity_id"], "entity_class": "Task"},
        ]
        shared = {
            "group_id": row["group_id"], "split": row["split"], "incident_id": row["group_id"],
            "prediction_time": item["prediction_time"], "review_status": row["review_status"],
            "window_evidence_pointer": f"/{state}",
        }
        for entity in objects:
            features.append({**shared, **entity, "candidate_label": "normal" if healthy else "fault"})
        if not healthy:
            roots.append({
                **shared, "candidate_entities": objects, "candidate_root_id": item["certificate_entity_id"],
                "candidate_affected_ids": [entry["entity_id"] for entry in objects[1:]],
                "candidate_dependency_path": [entry["entity_id"] for entry in objects],
                "dependency_available_at": item["available_at"],
            })
    return features, roots


def route_candidates(row):
    if row["review_status"] != "pending_independent_review":
        raise ValueError("Expected unreviewed observations")
    normal, fault, recovery = (row[state] for state in ("normal", "fault", "recovery"))
    if not (normal["prediction_time"] < row["injection_time"] < fault["observed_at"]
            < fault["prediction_time"] < row["restore_time"] < recovery["observed_at"]):
        raise ValueError("Route intervention crosses cutoff")
    features, rankings = [], []
    for state in ("normal", "fault", "recovery"):
        sample = row[state]
        healthy = state != "fault"
        if (
            (sample["route_id"], sample["application_id"]) != (normal["route_id"], normal["application_id"])
            or sample["destination_path"] != sample["backend_received_path"]
            or sample["destination_path"] != ("/internal/stock" if healthy else "/internal/missing")
            or sample["direct_backend_status"] != 200 or sample["proxied_status"] != (200 if healthy else 404)
            or not sample["observed_at"] <= sample["available_at"] < sample["prediction_time"]
        ):
            raise ValueError("Route identity, forwarding evidence or cutoff disagrees")
        shared = {
            "group_id": row["group_id"], "split": row["split"], "incident_id": row["group_id"],
            "prediction_time": sample["prediction_time"], "review_status": row["review_status"],
            "window_evidence_pointer": f"/{state}",
        }
        features.append({
            **shared, "entity_id": sample["route_id"], "entity_class": "Route",
            "candidate_label": "normal" if healthy else "fault",
        })
        if not healthy:
            rankings.append({
                **shared, "candidate_root_id": sample["route_id"], "candidate_affected_ids": [],
                "candidate_entities": [
                    {"entity_id": sample["route_id"], "entity_class": "Route"},
                    {"entity_id": sample["application_id"], "entity_class": "Application"},
                ],
                "candidate_dependency_path": [sample["route_id"], sample["application_id"]],
                "dependency_available_at": sample["available_at"],
            })
    return features, rankings


def infrastructure_candidates(row, scenario):
    if row["review_status"] != "pending_independent_review":
        raise ValueError("Expected unreviewed observations")
    normal, fault, recovery = (row[state] for state in ("normal", "fault", "recovery"))
    uid = normal["uid"]
    injection, restore = row["injection"], row["restore"]
    hpa = scenario == "hpa-stale-scale-target"
    classes = {
        "hpa-stale-scale-target": "HorizontalPodAutoscaler", "gateway-traffic-regression": "Gateway",
        "ingress-traffic-regression": "Ingress", "networkpolicy-traffic-regression": "NetworkPolicy",
    }
    cls = classes[scenario]
    if (
        not uid or injection["target_uid"] != uid or restore["target_uid"] != uid
        or not (normal["prediction_time"] < injection["started_at"] <= injection["finished_at"]
                < fault["observed_at"] < fault["prediction_time"]
                < restore["started_at"] <= restore["finished_at"]
                < recovery["observed_at"] < recovery["prediction_time"])
    ):
        raise ValueError("Infrastructure intervention timing or target identity disagrees")
    features, rankings = [], []
    dependent = {"entity_class": "Deployment" if hpa else "KubernetesService",
                 "entity_id": row["deployment_uid"] if hpa else normal["service_uid"]}
    for state in ("normal", "fault", "recovery"):
        sample = row[state]
        healthy = state != "fault"
        if sample["uid"] != uid or not sample["observed_at"] <= sample["available_at"] < sample["prediction_time"]:
            raise ValueError("Infrastructure observation crosses its cutoff or changes identity")
        if hpa:
            valid = (
                sample["target_name"] == "gnn12-hpa" and sample["able"] == "True"
                and sample["scaling_active"] == "True" and sample["cpu_utilization"] is not None
                if healthy else sample["target_name"] == "gnn12-hpa-absent"
                and sample["able"] == "False" and sample["reason"] == "FailedGetScale"
            )
        else:
            status = sample["routed_status"]
            if cls == "NetworkPolicy":
                effect = (sample["backend_ready_endpoints"] and sample["witness_status"] == 200
                          and status == (200 if healthy else None))
            else:
                effect = sample["direct_status"] == 200 and status in ((200,) if healthy else (404, 502, 503))
            valid = sample["class"] == cls and sample["service_uid"] == dependent["entity_id"] and effect
        if not valid:
            raise ValueError("Infrastructure state does not match the proposed outcome")
        shared = {
            "group_id": row["group_id"], "split": row["split"], "incident_id": row["group_id"],
            "prediction_time": sample["prediction_time"], "review_status": row["review_status"],
            "window_evidence_pointer": f"/{state}",
        }
        root = {"entity_id": uid, "entity_class": cls}
        features.append({**shared, **root, "candidate_label": "normal" if healthy else "fault"})
        if not healthy:
            rankings.append({
                **shared, "candidate_entities": [root, dependent], "candidate_root_id": uid,
                "candidate_affected_ids": [], "dependency_available_at": sample["available_at"],
            })
    return features, rankings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = (args.bundle / "manifest.json").read_bytes()
    manifest = json.loads(source)
    if manifest["test_materialized"] is not False or manifest["status"] != "pending_independent_review":
        raise ValueError("Expected unreviewed Train/Validation evidence")
    scenario = manifest["scenario_id"]
    builders = {
        "container-nonzero-exit-job-failed": job_candidates,
        "scheduled-container-exit-cronjob-outcome": job_candidates,
        "sandbox-required-read-permission-loss": access_candidates,
        "required-fixture-key-missing": config_candidates,
        "controller-availability-loss": controller_candidates,
        "namespace-configuration-admission-blocked": namespace_candidates,
        "storage-provisioner-unavailable": storage_candidates,
        "persistent-volume-mount-unavailable": mount_candidates,
        "tls-certificate-name-mismatch": tls_candidates,
        "loopback-route-target-path-mismatch": route_candidates,
    }
    infrastructure = {"hpa-stale-scale-target", "gateway-traffic-regression",
                      "ingress-traffic-regression", "networkpolicy-traffic-regression"}
    for kind in infrastructure:
        builders[kind] = lambda row, kind=kind: infrastructure_candidates(row, kind)
    if scenario not in builders:
        raise ValueError("Unsupported sandbox outcome scenario")
    groups, identities = set(), set()
    by_split = Counter()
    by_controller = Counter()
    features, rankings = [], []
    for filename, checksum in manifest["files"].items():
        path = args.bundle / filename
        if path.resolve().parent != args.bundle.resolve():
            raise ValueError("Evidence file escapes bundle")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != checksum:
            raise ValueError("Sandbox outcome evidence hash mismatch")
        row = json.loads(raw)
        if row["split"] not in ("train", "validation") or row["group_id"] in groups:
            raise ValueError("Unsupported split or duplicate group")
        groups.add(row["group_id"])
        decisions, roots = builders[scenario](row)
        if scenario == "sandbox-required-read-permission-loss":
            ids = list(row["traces"][0]["normal"]["entities"].values())
        elif scenario == "required-fixture-key-missing":
            ids = [trace[state][field] for trace in row["traces"] for state, field in (
                ("normal", "config_uid"), ("normal", "pod_uid"), ("fault", "pod_uid"),
            )]
        elif scenario == "controller-availability-loss":
            ids = [row["normal"]["uid"], *sorted({
                uid for phase in ("normal", "fault", "recovery") for uid in row[phase]["pods"]
            })]
            by_controller[row["normal"]["class"], row["split"]] += 1
        elif scenario == "namespace-configuration-admission-blocked":
            ids = [row["normal"]["namespace_uid"], row["normal"]["quota_uid"]]
        elif scenario == "storage-provisioner-unavailable":
            ids = [row[state][field] for state in ("normal", "fault")
                   for field in ("storage_class_uid", "pvc_uid", "pod_uid")]
        elif scenario == "persistent-volume-mount-unavailable":
            ids = [row[state][field] for state in ("normal", "fault")
                   for field in ("pv_uid", "pvc_uid", "pod_uid")]
        elif scenario == "tls-certificate-name-mismatch":
            ids = [row["normal"]["application_entity_id"], *(
                row[state][field] for state in ("normal", "fault", "recovery")
                for field in ("certificate_entity_id", "task_entity_id")
            )]
        elif scenario == "loopback-route-target-path-mismatch":
            ids = [row["normal"][field] for field in ("route_id", "application_id")]
        elif scenario in infrastructure:
            ids = [row["normal"]["uid"], row.get("deployment_uid") or row["normal"]["service_uid"]]
        else:
            fields = ["job_uid", "pod_uid", "container_id"]
            if scenario == "scheduled-container-exit-cronjob-outcome":
                fields.append("cronjob_uid")
            ids = [row[state][field] for state in ("normal", "fault")
                   for field in fields]
        if len(set(ids)) != len(ids) or identities.intersection(ids):
            raise ValueError("Reused identities in sandbox outcome groups")
        identities.update(ids)
        by_split[row["split"]] += 1
        for item in decisions + roots:
            item.update(source_file=filename, source_sha256=checksum, scenario_id=manifest["scenario_id"])
        features.extend(decisions)
        rankings.extend(roots)
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8-sig"))
    expected = {split: protocol["pilot"][f"{split}_groups"] for split in ("train", "validation")}
    if scenario == "controller-availability-loss":
        if by_controller != {(cls, split): count for cls in ("DaemonSet", "StatefulSet")
                             for split, count in expected.items()}:
            raise ValueError("Controller group counts differ from the protocol")
    elif by_split != expected:
        raise ValueError("Sandbox outcome group counts differ from the protocol")
    args.output.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for task, rows in (("gnn1", features), ("gnn2", rankings)):
        path = args.output / f"{task}-candidates.jsonl"
        blob = "".join(json.dumps(row) + "\n" for row in rows).encode()
        path.write_bytes(blob)
        hashes[path.name] = hashlib.sha256(blob).hexdigest()
    (args.output / "manifest.json").write_text(json.dumps({
        "status": "blocked_pending_independent_review",
        "test_materialized": False, "training_authorized": False,
        "class_config_sha256": protocol["class_config_sha256"],
        "source_manifest_sha256": hashlib.sha256(source).hexdigest(),
        "candidate_groups": dict(by_split), "files": hashes,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
