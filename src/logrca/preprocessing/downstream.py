"""Materialize observed windows and supervision contracts for downstream research."""

from collections import Counter
from pathlib import Path
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from logrca.preprocessing.gnn0_graph import LEGACY_EPOCH, TRACE_EPOCH, dump, rows
from logrca.schema import ACTION_SCHEMA

WINDOW = 30
RADIUS = 300
FIELDS = ("cpu", "mem", "workload", "error", "latency-50", "latency-90")


def write(output, filename, records, schema=None):
    pq.write_table(pa.Table.from_pylist(records, schema=schema), output / f"{filename}.parquet")


def prepare(root: Path, graph: Path, output: Path):
    source = root / "data/processed/unified-v3"
    shutil.copyfile(graph / "adjacency.parquet", output / "kg-snapshots.parquet")
    nodes = rows(graph, "nodes", ["entity_id", "split", "group_id", "source", "deployment_id"])
    ids = {row["entity_id"]: row for row in nodes}
    timeline = []
    for relation in rows(source, "relations"):
        a = ids.get(relation["source_entity_id"])
        b = ids.get(relation["target_entity_id"])
        if a is None or b is None or a["split"] != b["split"] or not relation["evidence_ids"]:
            continue
        if a["source"] != b["source"] or a["deployment_id"] != b["deployment_id"]:
            continue
        start = relation["valid_from_unix_seconds"]
        end = relation["valid_to_unix_seconds"]
        if relation["relation_type"] == "scheduled_on":
            start = (start - LEGACY_EPOCH) if start is not None else None
            end = (end - LEGACY_EPOCH) if end is not None else None
            basis = "borg_trace_us"
        else:
            basis = "unix_seconds" if start is not None else "undated"
        timeline.append(
            dict(
                relation_id=relation["relation_id"],
                source_entity_id=a["entity_id"],
                target_entity_id=b["entity_id"],
                split=a["split"],
                relation_type=relation["relation_type"],
                time_basis=basis,
                start=start,
                end=end,
                end_observed=end is not None,
                evidence_ids=relation["evidence_ids"],
                provenance=relation["provenance"],
            )
        )
    write(output, "kg-relation-events", timeline)

    cases = {}
    for incident in rows(source, "incidents"):
        if (
            incident["source_case_id"]
            and incident["fault_start_time_unix_seconds"] is not None
            and incident["provenance"]["source_id"] == "RCAEval-RE1-SS"
        ):
            cases[incident["source_case_id"]] = incident
    candidates = {}
    for entity in rows(source, "entities", ["entity_id", "source_case_id"]):
        case = cases.get(entity["source_case_id"])
        entity_id = entity["entity_id"]
        if case and entity_id in ids:
            candidates[entity_id] = case

    aggregate = {}
    relevant = ["entity_id", "timestamp_unix_seconds", "values", "observation_mask"]
    for batch in pq.ParquetFile(source / "observations.parquet").iter_batches(
        columns=relevant, batch_size=8192, use_threads=False
    ):
        for obs in batch.to_pylist():
            entity = obs["entity_id"]
            case = candidates.get(entity)
            stamp = obs["timestamp_unix_seconds"]
            if case is None or stamp is None:
                continue
            delta = stamp - case["fault_start_time_unix_seconds"]
            if not -RADIUS <= delta < RADIUS:
                continue
            bucket = delta // WINDOW
            state = aggregate.setdefault(
                (entity, bucket), (np.zeros(len(FIELDS)), np.zeros(len(FIELDS), dtype=np.int32), [])
            )
            status = dict(obs["observation_mask"] or [])
            values = dict(obs["values"] or [])
            for i, field in enumerate(FIELDS):
                value = values.get(field)
                if (
                    value is not None
                    and np.isfinite(value)
                    and status.get(field) in {"observed", "observed_no_error"}
                ):
                    state[0][i] += value
                    state[1][i] += 1
            state[2].append(stamp)
    windows, phases, ranking = [], [], []
    for (entity, bucket), (total, count, timestamps) in sorted(aggregate.items()):
        case = candidates[entity]
        start = case["fault_start_time_unix_seconds"] + bucket * WINDOW
        end = start + WINDOW
        windows.append(
            dict(
                entity_id=entity,
                incident_id=case["incident_id"],
                split=ids[entity]["split"],
                start_unix_seconds=start,
                end_unix_seconds=end,
                observations=len(timestamps),
                values=[
                    float(x) if n else None for x, n in zip(total / np.maximum(count, 1), count)
                ],
                observed_counts=count.tolist(),
                last_observation_age_seconds=end - max(timestamps),
            )
        )
        phases.append(
            dict(
                entity_id=entity,
                start_unix_seconds=start,
                incident_id=case["incident_id"],
                phase="pre_injection" if bucket < 0 else "post_injection",
                label_basis="recorded injection timestamp",
                evidence=case["provenance"],
            )
        )
    observed_ids = {window["entity_id"] for window in windows}
    for entity, case in sorted(candidates.items()):
        if entity not in observed_ids:
            continue
        ranking.append(
            dict(
                entity_id=entity,
                incident_id=case["incident_id"],
                split=ids[entity]["split"],
                cutoff_unix_seconds=case["fault_start_time_unix_seconds"] + RADIUS,
            )
        )
    supervision = []
    for label in rows(source, "labels", filters=[("target_type", "=", "root_cause")]):
        entity = label["target_entity_id"]
        if entity in observed_ids:
            supervision.append(
                dict(
                    entity_id=entity,
                    incident_id=candidates[entity]["incident_id"],
                    label_id=label["label_id"],
                    verification_status=label["verification_status"],
                    evidence_ids=label["evidence_ids"],
                )
            )
    write(output, "gnn1-temporal-windows", windows)
    write(output, "gnn1-phase-targets", phases)
    write(output, "gnn2-candidates", ranking)
    write(output, "gnn2-weak-targets", supervision)
    actions = [row for row in rows(source, "actions") if row["target_entity_id"] in ids]
    write(output, "gnn3-reference-actions", actions, ACTION_SCHEMA)
    dump(
        output / "manifest-research.json",
        dict(
            kg_timeline=len(timeline),
            timeline_kinds=dict(Counter(row["relation_type"] for row in timeline)),
            borg_unix_epoch_seconds=TRACE_EPOCH,
            borg_zero_tick="pre-trace sentinel",
            gnn1_windows=len(windows),
            fields=FIELDS,
            window_seconds=WINDOW,
            gnn1_incidents=len({row["incident_id"] for row in windows}),
            gnn2_candidates=len(ranking),
            gnn2_weak_targets=len(supervision),
            gnn2_incidents=len({row["incident_id"] for row in supervision}),
            gnn2_candidate_graph="RE1-SS service edges unavailable",
            gnn3_actions=len(actions),
            gnn3_status="supervision unavailable" if not actions else "reference data available",
            test_access="no Test windows or candidates exported",
            checkpoints_used=[],
        ),
    )
