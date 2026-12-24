"""Audit exact-window reuse and priority GNN2 evidence without approving labels."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SPLITS = ("train", "validation")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def source_bundles():
    index = {}
    for path in RESULTS.glob("gnn12-*/manifest.json"):
        manifest = read_json(path)
        if manifest.get("test_materialized") is not False or not isinstance(manifest.get("files"), dict):
            continue
        index[sha(path)] = (path.parent, manifest)
    return index


def read_source(bundle_index, manifest_sha, filename, expected):
    bundle, manifest = bundle_index[manifest_sha]
    source = bundle / filename
    if source.resolve().parent != bundle.resolve() or manifest["files"].get(filename) != expected:
        raise ValueError("Exact source file and manifest association is invalid")
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Checksum mismatch in raw incident trace")
    return source, json.loads(raw)


def audit_reuse(bundles):
    history = read_json(RESULTS / "gnn1-v8-joint-telemetry-histories-v3/report.json")
    missing = set(history["missing_classes_for_26_class_benchmark"])
    by_group = defaultdict(list)
    graphs = RESULTS / "gnn12-v8-incident-graph-index-v2/incident-graphs.jsonl"
    for graph in map(json.loads, graphs.read_bytes().splitlines()):
        if graph["split"] not in SPLITS:
            raise ValueError("Unexpected evaluation split")
        if graph["graph_kind"].startswith("observed_"):
            path = ROOT / graph["source_file"]
            if sha(path) != graph["source_sha256"]:
                raise ValueError("Topology evidence checksum changed")
            cutoff = graph["cutoff"]
            if not math.isfinite(cutoff) or any(
                edge["available_at"] >= cutoff or edge["source"] not in graph["nodes"]
                or edge["target"] not in graph["nodes"] for edge in graph["edges"]
            ):
                raise ValueError("Topology edge outside graph or unavailable at cutoff")
            by_group[graph["split"], graph["group_id"]].append(graph)

    results = []
    splits_by_group = {}
    for path in sorted(RESULTS.glob("gnn12-v8-*-input-v1")):
        manifest = read_json(path / "manifest.json")
        if manifest["test_materialized"] is not False:
            raise ValueError("Feature bundle contains Test")
        feature_file, = path.glob("*-features.jsonl")
        if sha(feature_file) != manifest["output_sha256"]:
            raise ValueError("Feature file checksum changed")
        for row in map(json.loads, feature_file.read_bytes().splitlines()):
            cls = row["entity_class"]
            if cls not in missing:
                continue
            uid, split, group = row["entity_id"], row["split"], row["group_id"]
            if split not in SPLITS or splits_by_group.setdefault(group, split) != split:
                raise ValueError("Feature group crosses splits")
            source, trace = read_source(bundles, manifest["source_manifest_sha256"],
                                        row["source_file"], row["source_sha256"])
            if (trace["split"], trace["group_id"]) != (split, group):
                raise ValueError("Feature differs from original group or split")
            samples = row["measurements"]
            cutoff = row["prediction_time"]
            if len(samples) != 3 or not all(m["observed_at"] <= m["available_at"] < cutoff for m in samples):
                raise ValueError("Expected three measured predecision windows")
            eligible = sorted({g["cutoff"] for g in by_group[split, group]
                               if g["cutoff"] <= cutoff and g["nodes"].get(uid) == cls})
            latest = -math.inf
            matches = 0
            for index, metric in enumerate(samples):
                end = samples[index + 1]["observed_at"] if index + 1 < len(samples) else cutoff
                options = [t for t in eligible if t > latest and metric["available_at"] < t <= end]
                if options:
                    latest = options[0]
                    matches += 1
            results.append({"entity_class": cls, "split": split, "group_id": group, "entity_id": uid,
                            "prediction_time": cutoff, "feature_measurements": len(samples),
                            "exact_observed_graph_cutoffs": len(eligible),
                            "matched_ordered_windows": matches,
                            "status": "three_window_candidates" if matches == 3 else "missing_cutoff_topology",
                            "source": source.relative_to(ROOT).as_posix()})
    return results


def audit_roots(bundles):
    path = RESULTS / "gnn12-v8-node-and-root-audit-v1/gnn2-priority-review.csv"
    results = []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            index = ROOT / row["candidate_file"]
            if not index.resolve().is_relative_to(RESULTS.resolve()):
                raise ValueError("Candidate path escapes results")
            manifest = read_json(index.parent / "manifest.json")
            if manifest["test_materialized"] is not False:
                raise ValueError("Unexpected Test materialization")
            if sha(index) != manifest["files"][index.name]:
                raise ValueError("Candidate evidence index checksum differs")
            witness = json.loads(index.read_bytes().splitlines()[int(row["candidate_line"]) - 1])
            split, group = row["split"], row["group_id"]
            if split not in SPLITS or (witness["split"], witness["group_id"]) != (split, group):
                raise ValueError("Exact source split/group changed")
            source, trace = read_source(bundles, manifest["source_manifest_sha256"],
                                        row["source_file"], row["source_sha256"])
            if (trace["split"], trace["group_id"]) != (split, group):
                raise ValueError("Raw source group differs from candidate")
            root, cls = row["proposed_root_id"], row["proposed_root_class"]
            candidate_ids = {obj["entity_id"] for obj in witness["candidate_entities"]}
            cutoff = witness["prediction_time"]
            if (
                root != witness["candidate_root_id"] or root not in candidate_ids
                or row["incident_id"] != witness["incident_id"] or float(row["cutoff"]) != cutoff
                or witness["source_sha256"] != row["source_sha256"]
            ):
                raise ValueError("Root identity or cutoff mismatch")
            edges = json.loads(row["proposed_edges_json"])
            if any(len(edge) != 2 or not set(edge) <= candidate_ids for edge in edges):
                raise ValueError("Proposed edge endpoint outside candidate set")
            if cls == "Deployment":
                dep = trace["selector_dependency"] if "selector_dependency" in trace else witness["selector_dependency"]
                normal, fault, recovered = (trace["samples"][name][-1] for name in ("baseline", "fault", "recovery"))
                if (
                    root != normal["deployment_uid"] or root != trace["samples"]["fault"][-1]["deployment_uid"]
                    or [dep["source_entity_id"], dep["target_entity_id"]] not in edges
                    or dep["target_entity_id"] != fault["service_uid"] or dep["available_at"] >= cutoff
                    or not trace["injection"]["finished_at"] < fault["observed_at"] <= fault["available_at"] < cutoff
                    or not cutoff < trace["restore"]["started_at"]
                    or (normal["probe"], fault["probe"], recovered["probe"]) != ("success", "no_response", "success")
                    or fault["ready_service_endpoint_pod_uids"]
                ):
                    raise ValueError("Deployment intervention/probe evidence is inconsistent")
                affected = [fault["service_uid"]]
                basis = "Replica intervention, endpoint loss, and restored Service probe support controlled root proposal."
                edge_note = "Selector association and Service impact observed; no independently adjudicated directed propagation edge."
            elif cls == "Certificate":
                normal, fault, recovery = (trace[name] for name in ("normal", "fault", "recovery"))
                if (
                    fault["certificate_entity_id"] != root
                    or fault["observed_peer_fingerprint"] != fault["configured_fingerprint"]
                    or (normal["http_status"], fault["tls_verify_code"], recovery["http_status"]) != (200, 62, 200)
                    or not fault["available_at"] < cutoff or witness["dependency_available_at"] >= cutoff
                ):
                    raise ValueError("Certificate fault–normal witness mismatch")
                affected = [fault["application_entity_id"], fault["task_entity_id"]]
                basis = "Exact presented certificate and hostname verification failure support controlled root proposal."
                edge_note = "Task failed its TLS request; an internal Application fault or directed Application→Task propagation was not independently established."
            else:
                raise ValueError("Unrecognized root proposal scenario")
            if not set(affected) <= candidate_ids:
                raise ValueError("Proposed affected entity outside candidate set")
            results.append({
                **row, "raw_evidence_path": source.relative_to(ROOT).as_posix(),
                "author_root_evidence": basis, "author_edge_evidence": edge_note,
                "observed_client_impact_ids": json.dumps(affected if cls == "Deployment" else affected[1:]),
                "unknown_entity_ids": json.dumps(sorted(candidate_ids - {root}
                                                        - set(affected if cls == "Deployment" else affected[1:]))),
                "independent_root_status": "pending", "independent_propagation_status": "pending",
            })
    return results


def review_queues(roots):
    candidates, edges = [], []
    for row in roots:
        key = {field: row[field] for field in (
            "split", "group_id", "incident_id", "cutoff", "source_sha256",
            "raw_evidence_path", "candidate_file", "candidate_line",
        )}
        review = {"reviewer_id": "", "reviewed_at": "", "decision": "", "review_evidence": ""}
        roles = {row["proposed_root_id"]: "root"}
        roles.update(dict.fromkeys(json.loads(row["observed_client_impact_ids"]), "affected"))
        roles.update(dict.fromkeys(json.loads(row["unknown_entity_ids"]), "unknown"))
        if len(roles) != int(row["candidate_count"]):
            raise ValueError("Candidate role queue does not cover the cutoff")
        candidates.extend({**key, "entity_id": entity, "proposed_role": role,
                           "reviewed_role": "", **review} for entity, role in sorted(roles.items()))
        edges.extend({**key, "source_entity_id": source, "target_entity_id": target,
                      "author_evidence": row["author_edge_evidence"], "effective_from": "",
                      "effective_until": "", "symptom_order_evidence": "", **review}
                     for source, target in json.loads(row["proposed_edges_json"]))
    return candidates, edges


def audit_shared_histories(dataset, candidates):
    report = read_json(dataset / "report.json")
    path = dataset / "entity-histories.jsonl"
    if report["test_materialized"] is not False or sha(path) != report["history_sha256"]:
        raise ValueError("GNN1 history source is not a frozen development dataset")
    keys = set()
    for line in path.read_bytes().splitlines():
        row = json.loads(line)
        if row["split"] not in SPLITS:
            raise ValueError("Unexpected split in GNN1 histories")
        keys.add((row["split"], row["group_id"], row["target_entity_id"], float(row["prediction_time"])))
    results = []
    for row in candidates:
        key = (row["split"], row["group_id"], row["entity_id"], float(row["cutoff"]))
        results.append({**row, "gnn1_history_status": "exact" if key in keys else "missing_exact_history"})
    return results


def aligned_ranking_queue(dataset, bundles):
    from collect_gnn12_propagation_sandbox import verify_trace

    sources = read_json(dataset / "report.json")["source_manifests_sha256"]
    histories = defaultdict(dict)
    for line in (dataset / "entity-histories.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        if row["target_entity_class"] in ("Deployment", "KubernetesService", "Certificate", "Application", "Task"):
            key = (row["source_bundle"], row["source_file"], row["source_sha256"],
                   row["split"], row["group_id"], row["prediction_time"])
            histories[key][row["target_entity_class"]] = row["target_entity_id"]
    result = []
    for (bundle, filename, digest, split, group, cutoff), entities in histories.items():
        deployment = set(entities) == {"Deployment", "KubernetesService"}
        tls = set(entities) == {"Certificate", "Application", "Task"}
        if not (deployment or tls):
            continue
        source, trace = read_source(bundles, sources[bundle], filename, digest)
        if deployment:
            if trace.get("scenario_id") != "deployment-scale-zero-service-unavailable" or cutoff != trace["cutoffs"]["fault"]:
                continue
            verify_trace(trace)
            fault = trace["samples"]["fault"][-1]
            expected = {"Deployment": fault["deployment_uid"], "KubernetesService": fault["service_uid"]}
            root, affected, unknown = "Deployment", "KubernetesService", []
        else:
            normal, fault, recovery = (trace[phase] for phase in ("normal", "fault", "recovery"))
            if cutoff != fault["prediction_time"]:
                continue
            if (not fault["observed_peer_fingerprint"]
                    or fault["observed_peer_fingerprint"] != fault["configured_fingerprint"]
                    or (normal["http_status"], fault["tls_verify_code"], recovery["http_status"]) != (200, 62, 200)
                    or not fault["observed_at"] <= fault["available_at"] < cutoff):
                raise ValueError("Aligned TLS witness mismatch")
            expected = {"Certificate": fault["certificate_entity_id"], "Application": fault["application_entity_id"],
                        "Task": fault["task_entity_id"]}
            root, affected, unknown = "Certificate", "Task", [entities["Application"]]
        if (split, group) != (trace["split"], trace["group_id"]) or expected != entities:
            raise ValueError("Aligned ranking candidate UID or group mismatch")
        result.append({
            "split": split, "group_id": group, "incident_id": trace.get("incident_id", group), "cutoff": cutoff,
            "proposed_root_class": root, "proposed_root_id": entities[root],
            "observed_affected_id": entities[affected], "unknown_entity_ids": json.dumps(unknown),
            "exact_history_candidate_ids": json.dumps(sorted(entities.values())),
            "source_sha256": digest, "raw_evidence_path": source.relative_to(ROOT).as_posix(),
            "independent_root_status": "pending", "independent_propagation_status": "pending",
            "reviewer_id": "", "reviewed_at": "", "review_evidence": "",
        })
    return result


def audit_ranking_scores(run, dataset, ranking):
    report = read_json(run / "report.json")
    scores_path = run / "gnn1-scores-for-gnn2.jsonl"
    raw = scores_path.read_bytes()
    if (report["status"] != "trained_supervised_development" or report["test_materialized"] is not False
            or report["history_sha256"] != read_json(dataset / "report.json")["history_sha256"]
            or hashlib.sha256(raw).hexdigest() != report["scores_for_gnn2"]["sha256"]):
        raise ValueError("GNN1 score run does not match the frozen development histories")
    rows = [json.loads(line) for line in raw.splitlines()]
    train_groups = {row["group_id"] for row in rows if row["split"] == "train"}
    scores = {}
    for row in rows:
        split, group = row["split"], row["group_id"]
        fit = set(row["training_groups"])
        policy = "group_oof" if split == "train" else "all_train_fixed_epochs"
        key = (split, group, row["target_entity_id"], float(row["prediction_time"]), row["source_sha256"])
        if (split not in SPLITS or group in fit or not fit or not fit <= train_groups
                or (split == "validation" and (fit != train_groups or group in train_groups))
                or row["training_policy"] != policy or key in scores
                or not 0 <= row["anomaly_probability"] <= 1):
            raise ValueError("Invalid or leaking GNN1 anomaly score")
        scores[key] = row["anomaly_probability"]
    return [
        {**row, "candidates_missing_scores": json.dumps([
            uid for uid in json.loads(row["exact_history_candidate_ids"])
            if (row["split"], row["group_id"], uid, float(row["cutoff"]), row["source_sha256"]) not in scores
        ])}
        for row in ranking
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--histories", type=Path)
    parser.add_argument("--gnn1-run", type=Path)
    args = parser.parse_args()
    if args.gnn1_run and not args.histories:
        parser.error("--gnn1-run requires --histories")
    bundles = source_bundles()
    reuse, roots = audit_reuse(bundles), audit_roots(bundles)
    if not reuse or not roots:
        raise ValueError("No candidate evidence to audit")
    candidates, edges = review_queues(roots)
    join = audit_shared_histories(args.histories, candidates) if args.histories else None
    aligned = aligned_ranking_queue(args.histories, bundles) if args.histories else []
    scored = audit_ranking_scores(args.gnn1_run, args.histories, aligned) if args.gnn1_run else []
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "gnn1-window-reuse.csv", reuse)
    write_csv(args.output / "gnn2-priority-evidence-review.csv", roots)
    write_csv(args.output / "gnn2-candidate-role-review.csv", candidates)
    write_csv(args.output / "gnn2-directed-edge-review.csv", edges)
    if join is not None:
        write_csv(args.output / "gnn2-gnn1-history-join.csv", join)
    if aligned:
        write_csv(args.output / "gnn2-aligned-ranking-review.csv", aligned)
    if scored:
        write_csv(args.output / "gnn2-ranking-score-audit.csv", scored)
    tracked_classes = sorted({r["entity_class"] for r in reuse})
    report = {
        "training_authorized": False, "test_materialized": False,
        "gnn1_legacy_decisions_examined": len(reuse), "gnn1_legacy_classes_examined": tracked_classes,
        "gnn1_reuse_result": dict(Counter(r["status"] for r in reuse)),
        "gnn1_legacy_classes_requiring_topology_collection": sorted(
            {r["entity_class"] for r in reuse if r["status"] != "three_window_candidates"}
        ),
        "gnn2_priority_cutoffs_reviewed_by_data_author": dict(Counter(r["split"] for r in roots)),
        "gnn2_candidate_role_rows": len(candidates), "gnn2_proposed_directed_edge_rows": len(edges),
        "gnn2_exact_gnn1_history_join": (
            dict(Counter(row["gnn1_history_status"] for row in join)) if join is not None else None
        ),
        "gnn2_aligned_ranking_cutoffs_pending_review": dict(Counter(row["split"] for row in aligned)),
        "gnn2_cutoffs_with_all_candidate_scores": sum(row["candidates_missing_scores"] == "[]" for row in scored),
        "gnn2_independently_approved_roots": 0, "gnn2_independently_reviewed_causal_edges": 0,
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
