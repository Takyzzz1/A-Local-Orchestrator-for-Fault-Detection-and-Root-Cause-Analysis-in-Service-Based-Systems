"""Build a conservative 66-class GNN0 coverage table from existing Train/Validation audits.

This is an analysis artifact only. It does not read raw data or Test, create labels,
modify splits/manifests, or claim row/group counts as independent identities.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/gnn0-unified-v3-training-balanced-cpu-v1/class-coverage.csv"
PROTOCOL = ROOT / "results/gnn0-unified-v3-training-balanced-cpu-v1/protocol.json"
AUDIT = ROOT / "results/logrca-full-system-audit-v1/GNN0_CLASS_AUDIT.csv"
TENSOR_TARGETS = ROOT / "data/processed/gnn0-dev-tensors-v2/targets.parquet"
UNIFIED_ENTITIES = ROOT / "data/processed/unified-v3/entities.parquet"
UNIFIED_LABELS = ROOT / "data/processed/unified-v3/labels.parquet"
TENSOR_GROUPS = ROOT / "data/processed/gnn0-dev-tensors-v2/groups.parquet"
FROZEN_NODES = ROOT / "data/processed/gnn0-frozen71-v2/nodes.parquet"
SUPPLEMENT_SPLITS = ROOT / "data/processed/telemetry-supplement-v1/splits.parquet"
SUPPLEMENT_META = ROOT / "data/processed/telemetry-supplement-v1/supplement.json"
GNN2_ROOT_MANIFEST = ROOT / "results/gnn2-root-label-reconciliation-v1/manifest.json"
GNN3_ACTION_REPORT = ROOT / "data/processed/gnn3-action-supervision-v1/coverage-report.json"
GNN3_WEAK_LABELS = ROOT / "data/processed/gnn3-action-supervision-v1/weak-recommendation-labels.parquet"
OUTDIR = ROOT / "results/gnn0-66-class-audit-v1"
OUT = OUTDIR / "class-coverage.csv"
REPORT = ROOT / "docs/GNN0_TO_GNN3_PROGRESS_AUDIT.md"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def rows_sha256(rows: list[dict], sort_keys: tuple[str, ...]) -> str:
    ordered = sorted(rows, key=lambda row: tuple(str(row.get(k, "")) for k in sort_keys))
    payload = json.dumps(ordered, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def main() -> None:
    required_inputs = (
        SOURCE,
        PROTOCOL,
        AUDIT,
        TENSOR_TARGETS,
        UNIFIED_ENTITIES,
        UNIFIED_LABELS,
        TENSOR_GROUPS,
        FROZEN_NODES,
    )
    missing_inputs = [str(path) for path in required_inputs if not path.is_file()]
    if missing_inputs:
        raise RuntimeError(
            "The retained 66-class coverage CSV is historical and cannot be "
            "regenerated after legacy-bundle retirement; missing inputs: "
            + ", ".join(missing_inputs)
        )
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if protocol.get("test_access") not in (None, "none", "not_accessed"):
        # This file records an existing statement, but must never authorize Test reads.
        # Exact known protocol values are checked below rather than inferred.
        if "no Test" not in str(protocol.get("test_access", "")):
            raise RuntimeError("Source protocol does not certify a development-only tensor cohort")
    gnn2_root = json.loads(GNN2_ROOT_MANIFEST.read_text(encoding="utf-8")) if GNN2_ROOT_MANIFEST.exists() else None
    gnn3_action = json.loads(GNN3_ACTION_REPORT.read_text(encoding="utf-8"))
    gnn2_splits = gnn2_root["split_coverage"] if gnn2_root else None
    gnn2_total = gnn2_root["total"] if gnn2_root else None
    gnn3_exec = gnn3_action["execution_and_outcomes"]
    gnn3_weak = gnn3_action["weak_recommendations"]
    gnn3_unknown = gnn3_action["candidate_review"]["unknown_null_grade_not_negative"]
    gnn3_split = gnn3_action["source_split"]
    gnn3_rows = pq.read_table(
        GNN3_WEAK_LABELS,
        columns=["rationale", "recommendation_text", "observed_evidence_summary", "evidence_locator",
                 "evidence_artifact_sha256", "preconditions", "execution_status", "outcome_status",
                 "label_tier", "source_split", "gnn3_group_role"],
    ).to_pylist()
    if len(gnn3_rows) != gnn3_weak["accepted_rows"] or any(
        row["source_split"] not in {"train", "validation"} for row in gnn3_rows
    ):
        raise RuntimeError("GNN3 weak supervision rows do not match the Train/Validation-only coverage report")
    gnn3_explanation_complete = sum(
        all(row.get(k) for k in ("rationale", "recommendation_text", "observed_evidence_summary",
                                 "evidence_locator", "evidence_artifact_sha256", "preconditions"))
        for row in gnn3_rows
    )

    with SOURCE.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 66 or len({r["class_name"] for r in rows}) != 66:
        raise RuntimeError(f"Expected the unchanged 66-class mapping; found {len(rows)} rows")
    with AUDIT.open(encoding="utf-8-sig", newline="") as f:
        audit = {r["class_name"]: r for r in csv.DictReader(f)}
    if set(audit) != {r["class_name"] for r in rows}:
        raise RuntimeError("Source audit class mapping differs; refusing implicit remapping")

    # The GNN0 tensor manifest states its tensor contains only Train/Validation.
    # Use those exact IDs as row filters against Unified V3: no source rows outside
    # this development ID set are materialized by the reconciliation below.
    targets = pq.read_table(TENSOR_TARGETS, columns=["entity_id", "split", "class_name"]).to_pylist()
    if any(t["split"] not in {"train", "validation"} for t in targets):
        raise RuntimeError("Development tensor contains a non-Train/Validation split")
    target_by_id = {t["entity_id"]: (t["split"], t["class_name"]) for t in targets}
    if len(target_by_id) != len(targets):
        raise RuntimeError("Duplicate development entity IDs; exact join is ambiguous")
    entity_ids = list(target_by_id)
    entity_rows = pq.read_table(
        UNIFIED_ENTITIES,
        columns=["entity_id", "identity_resolution_status", "collection_group_id"],
        filters=[("entity_id", "in", entity_ids)],
    ).to_pylist()
    if len(entity_rows) != len(entity_ids) or {e["entity_id"] for e in entity_rows} != set(entity_ids):
        raise RuntimeError("Not every development ID maps to exactly one Unified V3 entity")
    independent_statuses = {"authoritative_uid", "resolved", "trace_scoped_machine_id", "trace_scoped_job_task_id"}
    identity_ids: dict[tuple[str, str], set[str]] = {}
    groups: dict[tuple[str, str], set[str]] = {}
    unresolved: dict[tuple[str, str], int] = {}
    for e in entity_rows:
        split, class_name = target_by_id[e["entity_id"]]
        key = (class_name, split)
        if e["identity_resolution_status"] in independent_statuses:
            identity_ids.setdefault(key, set()).add(e["entity_id"])
        else:
            unresolved[key] = unresolved.get(key, 0) + 1
        if e["collection_group_id"]:
            groups.setdefault(key, set()).add(e["collection_group_id"])

    development_groups = pq.read_table(
        TENSOR_GROUPS, columns=["entity_id", "group_id", "split"]
    ).to_pylist()
    if any(g["split"] not in {"train", "validation"} for g in development_groups):
        raise RuntimeError("Group tensor contains a non-Train/Validation split")
    if len(development_groups) != len(target_by_id) or {g["entity_id"] for g in development_groups} != set(target_by_id):
        raise RuntimeError("Group tensor does not contain exactly one row per development entity")
    split_groups: dict[tuple[str, str], set[str]] = {}
    for g in development_groups:
        target = target_by_id.get(g["entity_id"])
        if target is None or target[0] != g["split"]:
            raise RuntimeError("Group tensor does not match exact development target lineage")
        split_groups.setdefault((target[1], target[0]), set()).add(g["group_id"])

    label_rows = pq.read_table(
        UNIFIED_LABELS,
        columns=["target_entity_id", "target_type", "value", "label_source", "verification_status"],
        filters=[("target_entity_id", "in", entity_ids)],
    ).to_pylist()
    provenance: dict[str, dict[str, int]] = {}
    for label in label_rows:
        if label["target_type"] != "entity_type":
            continue
        target = target_by_id.get(label["target_entity_id"])
        if target is None or str(label["value"]) != target[1]:
            continue
        source = str(label["label_source"] or "unknown")
        status = str(label["verification_status"] or "unknown")
        pair = f"{source}/{status}"
        class_counts = provenance.setdefault(target[1], {})
        class_counts[pair] = class_counts.get(pair, 0) + 1

    frozen_rows = pq.read_table(
        FROZEN_NODES,
        columns=["entity_id", "split", "feature_available"],
        filters=[("split", "in", ["train", "validation"])],
    ).to_pylist()
    frozen_matches = [r for r in frozen_rows if r["entity_id"] in target_by_id]
    frozen_split_mismatches = [r for r in frozen_matches if r["split"] != target_by_id[r["entity_id"]][0]]
    frozen_feature_classes = {
        name for name in {v[1] for v in target_by_id.values()}
        if all(any(r["entity_id"] in target_by_id and target_by_id[r["entity_id"]] == (split, name)
                   and r["feature_available"] for r in frozen_matches)
               for split in ("train", "validation"))
    }
    supplement_meta = json.loads(SUPPLEMENT_META.read_text(encoding="utf-8"))
    supplement_trainval = pq.read_table(
        SUPPLEMENT_SPLITS, columns=["capture_id", "group_id", "split"],
        filters=[("split", "in", ["train", "validation"])],
    ).to_pylist()

    OUTDIR.mkdir(parents=True, exist_ok=True)
    fields = [
        "class_id", "class_name", "train_entity_records", "validation_entity_records",
        "train_unique_source_identities", "validation_unique_source_identities",
        "train_collection_groups", "validation_collection_groups",
        "train_source_split_groups", "validation_source_split_groups",
        "train_unresolved_identity_records", "validation_unresolved_identity_records",
        "train_feature_backed_records", "validation_feature_backed_records",
        "train_feature_backed_groups", "validation_feature_backed_groups",
        "train_numeric_records", "validation_numeric_records",
        "train_numeric_groups", "validation_numeric_groups",
        "feature_support_both_splits", "label_provenance",
        "evidence_backed_target_adjacency_contacts", "protocol_gap", "processing_status",
    ]
    result = []
    for r in rows:
        a = audit[r["class_name"]]
        train_n = int(r["train_labeled_entities"])
        val_n = int(r["validation_labeled_entities"])
        train_feat = int(r["train_feature_backed_entities"])
        val_feat = int(r["validation_feature_backed_entities"])
        feat_both = train_feat > 0 and val_feat > 0
        result.append({
            "class_id": r["class_id"], "class_name": r["class_name"],
            "train_entity_records": train_n, "validation_entity_records": val_n,
            "train_unique_source_identities": len(identity_ids.get((r["class_name"], "train"), set())),
            "validation_unique_source_identities": len(identity_ids.get((r["class_name"], "validation"), set())),
            "train_collection_groups": len(groups.get((r["class_name"], "train"), set())),
            "validation_collection_groups": len(groups.get((r["class_name"], "validation"), set())),
            "train_source_split_groups": len(split_groups.get((r["class_name"], "train"), set())),
            "validation_source_split_groups": len(split_groups.get((r["class_name"], "validation"), set())),
            "train_unresolved_identity_records": unresolved.get((r["class_name"], "train"), 0),
            "validation_unresolved_identity_records": unresolved.get((r["class_name"], "validation"), 0),
            "train_feature_backed_records": train_feat,
            "validation_feature_backed_records": val_feat,
            "train_feature_backed_groups": r["train_feature_backed_groups"],
            "validation_feature_backed_groups": r["validation_feature_backed_groups"],
            "train_numeric_records": r["train_numeric_entities"],
            "validation_numeric_records": r["validation_numeric_entities"],
            "train_numeric_groups": r["train_numeric_groups"],
            "validation_numeric_groups": r["validation_numeric_groups"],
            "feature_support_both_splits": "yes" if feat_both else "no",
            "label_provenance": "; ".join(
                f"{pair}={count}" for pair, count in sorted(provenance.get(r["class_name"], {}).items())
            ) or a.get("label_provenance", "unknown"),
            "evidence_backed_target_adjacency_contacts": a.get("edge_support", "unknown"),
            "protocol_gap": (
                "Collection groups and resolved identity statuses are counted, but group independence is not adjudicated; "
                "no evidence-backed target adjacency; validation support absent or insufficiently independent"
            ),
            "processing_status": (
                "PARTIAL: feature support in both splits; protocol qualification not established"
                if feat_both else "BLOCKED: feature support missing in at least one split"
            ),
        })

    with OUT.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(result)
    manifest = {
        "artifact": "GNN0 66-class Train/Validation coverage audit v1",
        "generator": {
            "path": "scripts/build_gnn0_66_class_coverage_audit_v1.py",
            "sha256": sha256(Path(__file__)),
        },
        "scope": "development Train/Validation only",
        "test_opened": False,
        "mapping_rows": len(result),
        "inputs": {
            str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p)
            for p in (SOURCE, PROTOCOL, AUDIT, TENSOR_TARGETS, TENSOR_GROUPS, SUPPLEMENT_META,
                      GNN3_ACTION_REPORT, GNN3_WEAK_LABELS, *([GNN2_ROOT_MANIFEST] if gnn2_root else []))
        },
        "exact_train_validation_lineage_joins": {
            "selected_entity_rows": len(entity_rows),
            "entity_rows_sha256": rows_sha256(entity_rows, ("entity_id",)),
            "selected_label_rows_for_development_entity_ids": len(label_rows),
            "label_rows_sha256": rows_sha256(label_rows, ("target_entity_id", "target_type", "value")),
            "source_rows_outside_development_entity_id_set_materialized": False,
        },
        "existing_source_recovery_checks": {
            "frozen71_train_validation_rows": len(frozen_rows),
            "frozen71_exact_id_matches": len(frozen_matches),
            "frozen71_exact_id_split_mismatches": len(frozen_split_mismatches),
            "frozen71_rows_marked_feature_available": sum(bool(r["feature_available"]) for r in frozen_matches),
            "frozen71_classes_with_feature_available_both_splits": sorted(frozen_feature_classes),
            "frozen71_train_validation_rows_sha256": rows_sha256(frozen_rows, ("entity_id",)),
            "telemetry_supplement_license": supplement_meta.get("license"),
            "telemetry_supplement_compose_sha256": supplement_meta.get("compose_sha256"),
            "telemetry_supplement_train_validation_records": len(supplement_trainval),
            "telemetry_supplement_train_validation_splits": sorted({r["split"] for r in supplement_trainval}),
            "telemetry_supplement_train_validation_groups": len({r["group_id"] for r in supplement_trainval}),
            "telemetry_supplement_train_validation_rows_sha256": rows_sha256(supplement_trainval, ("capture_id",)),
        },
        "output": {"path": str(OUT.relative_to(ROOT)).replace("\\", "/"), "sha256": sha256(OUT)},
        "limitations": [
            "Records and feature groups are not asserted to be independent source identities.",
            "Per-class label provenance is reported from exact entity-ID joins; provenance category semantics remain those of the source ledger.",
            "The existing audit reports zero evidence-backed selected-target adjacency contacts.",
            "No threshold or internal strictly_qualified flag is treated as the research eligibility protocol.",
            "This audit adds no data and does not modify source artifacts.",
        ],
    }
    manifest_path = OUTDIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = [
        "# LogRCA GNN0–GNN3 data readiness and checklist",
        "",
        "**Updated:** 2026-12-02  **Scope:** existing Unified V3 development data, Train/Validation only.",
        "",
        "## Checklist status",
        "",
        "| Item | Status | Evidence / blocker |",
        "|---|---|---|",
        "| A. Preserve the 66 original GNN0 class mapping; do not infer new classes | DONE | Coverage source has 66 distinct mapped classes; mapping was copied unchanged. |",
        "| B. Report Train/Validation records and feature support for every class | DONE | Full table below; CSV and manifest are linked in the repository. |",
        "| C. Audit independent identities/groups per class | DONE WITH LIMITATION | Exact source identities, collection groups, and split groups are counted for all classes; only Task/Host have resolved identity statuses, and application/deployment independence is not established. |",
        "| D. Balance eligible GNN0 data from evidence-backed sources | BLOCKED | No compatible new Train/Validation records were found. Reweighting/sampling cannot repair missing features, labels, groups, or Validation support. |",
        "| E. Prepare GNN1 incident/onset benchmark | DATA READY — LIMITED BENCHMARK | RCAEval source index verifies 105 controlled injections (85 Train / 20 Validation; 17 / 4 groups); one application family and no deployment identity. |",
        f"| F. Prepare GNN2 root ranking | {'FEATURE-ONLY DATA READY — GRAPH BLOCKED' if gnn2_root else 'BLOCKED'} | {'Authoritative source root labels map exactly to all 105 case targets; candidate feature coverage is 1,575/1,576, but verified graph adjacency is absent.' if gnn2_root else 'No authoritative root label reconciliation artifact yet.'} |",
        f"| G. Prepare GNN3 action and explanation supervision | PARTIAL | {gnn3_explanation_complete}/{len(gnn3_rows)} weak rows include rationale, evidence summary/locator/hash, and preconditions; all are weak-tier; verified executions={gnn3_exec['verified_executed']}, outcomes={gnn3_exec['outcome_success_or_failure_verified']}. |",
        "| H. Claim 66-class or >88% end-to-end performance | NOT PASSED | Only a narrow development cohort is supported; scorecard gates require independent labels/groups and locked evaluation. |",
        "",
        "## GNN0 66-class coverage",
        "",
        "Entity records and unique source identities are joined by exact entity ID from the Train/Validation tensor to Unified V3. A source identity is counted only when its `identity_resolution_status` is in the repository's independent identity status set. Source collection groups and split groups are reported separately; counts alone do not establish deployment-level independence. Label provenance is an exact-ID join, reported as source/verification-status counts. Feature-backed counts/groups come from the existing feature coverage artifact.",
        "",
        "| ID | Class | Train / Val records | Resolved identities T / V | Collection groups T / V | Split groups T / V | Feature records T / V | Feature groups T / V | Numeric T / V | Feature both | Label source / verification counts | Evidence-backed target adjacency | State |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|:---:|---|---|---|",
    ]
    for x in result:
        state = "Partial" if x["feature_support_both_splits"] == "yes" else "Blocked"
        lines.append(
            f"| {x['class_id']} | {x['class_name']} | {x['train_entity_records']} / {x['validation_entity_records']} | "
            f"{x['train_unique_source_identities']} / {x['validation_unique_source_identities']} | "
            f"{x['train_collection_groups']} / {x['validation_collection_groups']} | "
            f"{x['train_source_split_groups']} / {x['validation_source_split_groups']} | "
            f"{x['train_feature_backed_records']} / {x['validation_feature_backed_records']} | "
            f"{x['train_feature_backed_groups']} / {x['validation_feature_backed_groups']} | "
            f"{x['train_numeric_records']} / {x['validation_numeric_records']} | {x['feature_support_both_splits']} | "
            f"{x['label_provenance']} | {x['evidence_backed_target_adjacency_contacts']} | {state} |"
        )
    lines += [
        "",
        "## Summary and next data work",
        "",
        f"- 66 original labeled classes are present in the mapping; {sum(int(x['train_entity_records']) > 0 for x in result)} have Train records and {sum(int(x['validation_entity_records']) > 0 for x in result)} have Validation records.",
        f"- {sum(x['feature_support_both_splits'] == 'yes' for x in result)} have at least one feature-backed record on both splits; the prior numeric criterion reports 18. These counts alone do not establish protocol eligibility.",
        f"- Exact identity-status join finds resolved source identities in {sum(int(x['train_unique_source_identities']) > 0 for x in result)} Train classes and {sum(int(x['validation_unique_source_identities']) > 0 for x in result)} Validation classes; both are Task and Host. Task rows span one collection source in Validation and three in Train, while the tensor split contains many task/job groups. These are not independent deployment holdouts.",
        f"- Frozen-71 exact-ID crosswalk finds {len(frozen_matches)} matches, {len(frozen_split_mismatches)} split mismatches, and {sum(bool(r['feature_available']) for r in frozen_matches)} rows feature-available under its older contract across {len(frozen_feature_classes)} classes with support on both splits. That flag may represent numeric features, text, or graph connectivity; it cannot be copied as a Unified V3 feature. The old package is not merged.",
        f"- The Apache-2.0 telemetry supplement has {len(supplement_trainval)} development rows in split(s) {', '.join(sorted({r['split'] for r in supplement_trainval})) or 'none'}, across {len({r['group_id'] for r in supplement_trainval})} groups. It has no Validation rows and only two local samples, so it cannot improve class validation coverage and remains outside Unified V3.",
        "",
        "## GNN1–GNN3 evidence readiness",
        "",
        "| Stage | Evidence recovered / current coverage | Remaining gate |",
        "|---|---|---|",
        "| GNN1 incident/onset benchmark | 105 RE1-SS cases have exact `source_record_id == cases.case` lineage; official injection time matches every incident fault-start time. 85 Train / 20 Validation, 17 / 4 disjoint source groups. | Controlled Sock Shop benchmark only; no independent application/deployment holdout. Do not interpret as 66 GNN0 classes or production incident coverage. |",
        (f"| GNN2 root ranking | 105/105 authoritative `root_cause_service` targets map to one exact candidate each; 1,576 candidate rows (105 positives, 1,471 benchmark non-root candidates), 1,575 feature-supported rows, all positives feature-supported; existing weak targets agree 105/105. Snapshot cutoff is exactly +300 s after injection. | All candidates are capture-scoped metric subjects; one Train non-root candidate lacks features; no time-valid evidence-backed KG adjacency; one application family and deployment IDs are absent. Data supports a supervised feature-only benchmark, not a message-passing GNN claim. |" if gnn2_root else "| GNN2 root ranking | No exact source root label crosswalk yet. | Keep blocked until source case ground truth and candidate endpoint IDs reconcile. |"),
        f"| GNN3 action | {gnn3_explanation_complete}/{len(gnn3_rows)} weak rows include rationale, evidence summary, locator, artifact checksum, and preconditions; statuses are execution=`not_observed`, outcome=`unknown`; {gnn3_unknown} other candidates remain unknown; weak-fit groups={gnn3_split['weak_fit_groups']}, source-validation groups={gnn3_split['source_validation_groups']}. | This is a traceable weak recommendation ledger, not learned/causal explanation. Verified executions/outcomes are both zero; keep unknown masked and action correctness blocked. |",
        "",
        "## Evidence needed to close remaining gates",
        "",
        "| Gate | Required evidence before the status can advance |",
        "|---|---|",
        "| C — independent groups | Exact source lineage showing which split groups are independent at the relevant sampling unit; separate application/deployment groups where the claim is cross-application or cross-deployment. Existing IDs/groups must not be relabeled to imply independence. |",
        "| D — GNN0 coverage | Licensed, provenance-traceable Train/Validation feature evidence for the classes still lacking support, plus correct identity and group/split lineage. Existing featureless records cannot be repaired by reweighting or duplication. |",
        "| E — GNN1 scope | Another permitted application/system with exact injection or adjudicated incident onset labels and group-disjoint Train/Validation; current RE1-SS is a single-system controlled benchmark. |",
        "| F — GNN2 graph | Direct, time-valid relation evidence with exact endpoint IDs and compatible split/cutoff; retain declarative edges separately. Current RCAEval labels support feature-only ranking, not message passing. |",
        "| G — GNN3 actions | Exact target mapping plus observed action execution/attempt, timestamp, actor/context, evidence, and verified outcome. Independent review is required; unknown and simulated records stay masked. |",
        "| H — >88% claim | Train all eligible stages, freeze thresholds/checkpoints, then evaluate on a locked independent cohort with normal exposure, adjudicated root causes, and group-bootstrap intervals required by `gnn-scorecard.md`. |",
        "",
        "- The strongest documented class concentration is Task. Do not duplicate Task or other rows to make a balanced table. Seek additional licensed, provenance-traceable development evidence only where source identity, split/group assignment, feature lineage, and label basis can be retained.",
        "- Keep class mapping intact. Mark unsupported classes missing; do not synthesize incidents from entity classes. Collect independently evidenced incident episodes, then link involved entities only through exact source IDs/lineage and label their role as root, propagated, affected, non-cause, or unknown only where evidence supports it.",
        "- For each potential addition, first reconcile source IDs and lineage; then validate feature conversion and missingness; then establish independent group and split; then verify label provenance and time-valid evidence-backed relations. Only after coverage passes the repository protocol should training readiness be reconsidered.",
        "",
        "## Artifacts and integrity",
        "",
        f"- Detailed CSV: [`{OUT.relative_to(ROOT).as_posix()}`]({OUT.relative_to(ROOT).as_posix()})",
        f"- Source checksums and output checksum: [`{manifest_path.relative_to(ROOT).as_posix()}`]({manifest_path.relative_to(ROOT).as_posix()})",
        ("- GNN2 evidence crosswalk: [`results/gnn2-root-label-reconciliation-v1/manifest.json`](../results/gnn2-root-label-reconciliation-v1/manifest.json), with case and candidate CSVs in the same directory." if gnn2_root else ""),
        "- Source coverage: `results/gnn0-unified-v3-training-balanced-cpu-v1/class-coverage.csv`; eligibility context: corresponding `protocol.json`; label/edge limitations: `results/logrca-full-system-audit-v1/GNN0_CLASS_AUDIT.csv`.",
        "- The GNN2 sidecar derives candidate labels from the benchmark's documented ground truth; it does not modify Unified V3, existing weak labels, raw source, historical splits, checkpoints, or source manifests. The GNN0 audit adds no entity records, features, incidents, or graph edges. No Test rows or labels were materialized.",
        "- Internal `strictly_qualified` flags and floor values were not treated as research acceptance criteria. The research scorecard remains the governing claim gate.",
        "",
    ]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"rows={len(result)}; feature_supported_both={sum(x['feature_support_both_splits']=='yes' for x in result)}")
    print(f"csv_sha256={manifest['output']['sha256']}")
    print(f"report={REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
