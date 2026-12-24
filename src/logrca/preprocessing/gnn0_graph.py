"""Build split-safe GNN0 inputs and retain the evidence behind every edge."""

import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from logrca.adapters.rcaeval_re2_traces import build as build_traces
from logrca.adapters.unified_dataset import INDEPENDENT_IDENTITY_STATUSES

LEGACY_EPOCH = 1_304_290_200
TRACE_EPOCH = LEGACY_EPOCH - 600
BORG_CUTOFF_US = 900_000_000
BORG_SOURCE = "google-clusterdata-2011-2-host-tasks-v2"
SPLITS = ("train", "validation")
OBSERVED = {"observed", "observed_no_error"}
WORDS = re.compile(r"[a-z]{2,}")


def rows(folder, name, columns=None, filters=None):
    return pq.read_table(
        folder / f"{name}.parquet", columns=columns, filters=filters, use_threads=False
    ).to_pylist()


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def connectivity(size, edges):
    parent = np.arange(size)
    degree = np.zeros(size, dtype=np.int32)

    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in edges:
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parent[root_b] = root_a
        degree[a] += 1
        degree[b] += 1
    components = Counter(find(i) for i in range(size))
    isolated = int(np.count_nonzero(degree == 0))
    return dict(
        nodes=size,
        edges=len(edges),
        isolated_nodes=isolated,
        connected_components=len(components),
        largest_component_nodes=max(components.values(), default=0),
        graph_coverage=(size - isolated) / max(size, 1),
    )


def rebalance_development_groups(metadata):
    """Move small complete groups only when the number of supported class/split pairs grows."""
    by_group = defaultdict(list)
    counts = Counter((r["target"], r["split"]) for r in metadata)
    for r in metadata:
        if r["source"] not in {BORG_SOURCE, "re2", "re2-observability", "rcaeval-re1-ss"}:
            by_group[r["group_id"]].append(r)
    moves = []
    for group, members in sorted(by_group.items(), key=lambda item: (len(item[1]), item[0])):
        source = members[0]["split"]
        if any(r["split"] != source for r in members):
            raise ValueError(f"group crosses splits: {group}")
        destination = "validation" if source == "train" else "train"
        labels = Counter(r["target"] for r in members)
        gains = sum(counts[k, destination] == 0 for k in labels)
        losses = sum(counts[k, source] == n for k, n in labels.items())
        if gains > 0 and losses == 0:
            for k, n in labels.items():
                counts[k, source] -= n
                counts[k, destination] += n
            for r in members:
                r["split"] = destination
            moves.append(
                dict(group_id=group, records=len(members), source=source, destination=destination)
            )
    return moves


def prepare(root, output, frozen=False, *, unlocked_test=False):
    if unlocked_test and not frozen:
        raise ValueError("sealed evaluation requires the frozen ontology")
    partitions = ("test",) if unlocked_test else SPLITS
    original = root / "data" / "processed" / "unified-v5"
    prior = root / "data" / "processed" / "gnn0-dev-tensors-v5"
    manifest = json.loads((original / "dataset_manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["sha256"].items():
        with (original / name).open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                raise ValueError(f"invalid Unified V5 checksum: {name}")
    if frozen:
        catalog = root / "data/processed/unified-extension-v2"
        freeze = json.loads((catalog / "catalog.json").read_text(encoding="utf-8"))
        folders = tuple(root / folder for folder in freeze["members"])
        trace = next(folder for folder in folders if folder.name == "rcaeval-re2")
        for folder, files in freeze["members"].items():
            for name, expected in files.items():
                with (root / folder / name).open("rb") as file:
                    if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                        raise ValueError(f"invalid frozen member: {folder}/{name}")
    else:
        trace = output / "rcaeval-re2"
        trace.mkdir()
        build_traces(root, trace)
        folders = (original, trace)
    original_counts = list(csv.DictReader((original / "class-coverage.csv").open(encoding="utf-8")))
    old_metrics = json.loads((prior / "metrics.json").read_text(encoding="utf-8"))
    old_classes = next(
        obj
        for obj in old_metrics.values()
        if isinstance(obj, dict) and "Service" in obj and "Host" in obj
    )
    report = []
    for row in original_counts:
        name = row["entity_type"]
        old = old_classes.get(name, {})
        report.append(
            dict(
                entity_type=name,
                **{s: int(row[f"{s}_source_labeled_records"]) for s in (*SPLITS, "test")},
                independent_identities=int(row["independent_runtime_entities"]),
                observations=int(row["observation_records"]),
                train_valid_numeric=old.get("train_featured_entities", 0),
                validation_valid_numeric=old.get("validation_featured_entities", 0),
                eligible_tensor_v5=bool(old.get("eligible_for_development")),
                eligible_prior_mlp=name in {"Task", "Host"},
            )
        )
    with (output / "unified-v5-classes.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(report[0]))
        writer.writeheader()
        writer.writerows(report)
    dump(
        output / "unified-v5-summary.json",
        {
            **json.loads((original / "metrics.json").read_text(encoding="utf-8"))["counts"],
            "valid_numeric_classes_train_or_validation": sum(
                row["train_valid_numeric"] > 0 or row["validation_valid_numeric"] > 0
                for row in report
            ),
            "eligible_tensor_v5": sum(row["eligible_tensor_v5"] for row in report),
            "eligible_prior_mlp": 2,
            "missing_classes": [
                r["entity_type"] for r in report if not sum(r[s] for s in (*SPLITS, "test"))
            ],
        },
    )

    ontology = {r["entity_type"]: i for i, r in enumerate(report)}
    blocked = {word for name in ontology for word in WORDS.findall(name.lower())}
    blocked.update({"release", "name", "chart", "template", "unknown", "placeholder"})
    spec = json.loads((prior / "feature-spec.json").read_text(encoding="utf-8"))
    keys = sorted(
        {
            k.split(".", 1)[1]
            for k in spec["feature_names"]
            if k.split(".", 1)[1]
            not in {
                "event_type",
                "task_lifecycle_event",
                "priority",
                "scheduling_class",
                "platform_id",
            }
        }
        | {"duration_seconds"}
    )
    if frozen:
        physical = {
            "capacity_cpu",
            "capacity_memory",
            "cpu",
            "cpu_request_cores",
            "disk_request",
            "duration_seconds",
            "elapsed_ns",
            "error",
            "hits_delta",
            "latency-50",
            "latency-90",
            "mem",
            "memory_request",
            "misses_delta",
            "payload_bytes",
            "pending",
            "response_bytes",
            "rss_bytes",
            "status",
            "workload",
        }
        additions = {
            "dependency_count",
            "declared_mount_count",
            "threads",
            "rx_bytes",
            "tx_bytes",
            "rx_packets",
            "tx_packets",
            "message_bytes",
            "series_measurement",
        }
        measured = {
            f".{i}.{key}"
            for i in range(6)
            for key in ("elapsed_ns", "status", "requests", "connections", "response_bytes")
        }
        keys = sorted(physical | additions | measured | {"healthy_status"})
        coverage_rows = list(csv.DictReader((catalog / "coverage.csv").open(encoding="utf-8")))
        classes = [
            r["entity_type"]
            for r in coverage_rows
            if any(int(r[split]) for split in ("train", "validation", "test"))
        ]
        if len(classes) != 71:
            raise ValueError("expected exactly 71 frozen classes")
        ontology = {name: i for i, name in enumerate(classes)}
        dump(output / "class-mapping.json", ontology)
    fields = {k: i for i, k in enumerate(keys)}
    metadata = []
    targets = {}
    for folder in folders:
        split_rows = rows(folder, "splits", filters=[("split", "in", partitions)])
        split_map = {r["capture_id"]: (r["split"], r["group_id"]) for r in split_rows}
        targets.update(
            {
                r["target_entity_id"]: r["value"]
                for r in rows(
                    folder,
                    "labels",
                    ["target_entity_id", "value"],
                    [("target_type", "=", "entity_type")],
                )
                if r["target_entity_id"] in split_map
            }
        )
        for entity in rows(
            folder,
            "entities",
            [
                "entity_id",
                "representation",
                "display_name",
                "attributes",
                "deployment_id",
                "application_family",
                "identity_resolution_status",
            ],
        ):
            entity_id = entity["entity_id"]
            if entity_id in targets and entity_id in split_map:
                split, group = split_map[entity_id]
                entity.update(
                    split=split,
                    group_id=group,
                    target=targets[entity_id],
                    source=BORG_SOURCE
                    if entity_id.startswith(BORG_SOURCE + ":")
                    else entity_id.split(":")[0],
                )
                if frozen and entity["representation"] == "runtime_os_measurement":
                    entity["source"] = "local-windows"
                metadata.append(entity)
    if frozen:
        test_count = sum(int(r["test"]) for r in coverage_rows)
        changes = [] if unlocked_test else rebalance_development_groups(metadata)
        dump(output / "group-moves.json", changes)
        expected = test_count if unlocked_test else freeze["totals"]["entities"] - test_count
        if len(metadata) != expected:
            raise ValueError("frozen split size mismatch")
    metadata.sort(key=lambda r: (r["split"], r["entity_id"]))
    index = {r["entity_id"]: i for i, r in enumerate(metadata)}
    n, width = len(metadata), len(fields)
    sums = np.zeros((n, width), dtype=np.float32)
    counts = np.zeros((n, width), dtype=np.int32)
    masks = np.zeros((n, width), dtype=bool)
    text = np.zeros((n, 48), dtype=np.float32)
    first = np.full(n, np.inf)
    last = np.full(n, -np.inf)
    freshness = np.full(n, np.nan, dtype=np.float32)
    timed_count = np.zeros(n, dtype=np.int32)

    def add_text(i, value):
        for word in set(WORDS.findall(value.lower()[:180])) - blocked:
            if len(word) > 30:
                continue
            hashed = hashlib.blake2s(word.encode(), digest_size=2).digest()
            text[i, int.from_bytes(hashed, "little") % text.shape[1]] = 1

    def add_numeric(i, key, value):
        col = fields.get(key)
        if col is None or value is None:
            return
        try:
            number = float(value)
        except (ValueError, TypeError):
            return
        if math.isfinite(number):
            sums[i, col] += math.copysign(math.log1p(abs(number)), number)
            counts[i, col] += 1
            masks[i, col] = True

    for i, entity in enumerate(metadata):
        if entity["representation"] == "declarative_kubernetes_object" and entity["display_name"]:
            add_text(i, entity["display_name"])
        if entity["representation"] != "borg_machine":
            for key, value in entity["attributes"] or []:
                add_numeric(i, key, value)

    columns = [
        "entity_id",
        "timestamp_unix_seconds",
        "values",
        "payload",
        "observation_mask",
        "measurement_age_seconds",
    ]
    for folder in folders:
        for batch in pq.ParquetFile(folder / "observations.parquet").iter_batches(
            columns=columns, batch_size=8192, use_threads=False
        ):
            for obs in batch.to_pylist():
                i = index.get(obs["entity_id"])
                if i is None:
                    continue
                entity = metadata[i]
                stamp = obs["timestamp_unix_seconds"]
                if entity["source"] == BORG_SOURCE:
                    if stamp is None:
                        continue
                    if entity["representation"] == "borg_task":
                        tick = stamp - LEGACY_EPOCH
                        if tick < 600_000_000 or tick > BORG_CUTOFF_US:
                            # Trace timestamp zero denotes activity before the trace window.
                            # Numeric resource fields can be used, timing cannot.
                            if tick != 0:
                                continue
                            stamp = None
                        else:
                            stamp = TRACE_EPOCH + tick / 1e6
                    elif not TRACE_EPOCH + 600 <= stamp <= TRACE_EPOCH + BORG_CUTOFF_US / 1e6:
                        continue

                if stamp is not None:
                    first[i] = min(first[i], stamp)
                    last[i] = max(last[i], stamp)
                    timed_count[i] += 1
                age = obs["measurement_age_seconds"]
                if age is not None and math.isfinite(age) and age >= 0:
                    freshness[i] = age if np.isnan(freshness[i]) else min(freshness[i], age)
                observed = dict(obs["observation_mask"] or [])
                for key, val in obs["values"] or []:
                    if observed.get(key) in OBSERVED:
                        if (
                            frozen
                            and folder.name == "rcaeval-re2-observability-v1"
                            and key == "value"
                        ):
                            key = "series_measurement"
                        add_numeric(i, key, val)
                if folder == trace and obs["payload"]:
                    add_text(i, json.loads(obs["payload"])["operation"])

    edges = []
    skipped = Counter()
    for folder in folders:
        for relation in rows(folder, "relations"):
            a, b = (index.get(relation[k]) for k in ("source_entity_id", "target_entity_id"))
            if a is None or b is None:
                skipped["outside_development"] += 1
                continue
            src, dst = metadata[a], metadata[b]
            if src["split"] != dst["split"] or src["source"] != dst["source"]:
                raise ValueError("relation crosses source or split")
            if src["deployment_id"] != dst["deployment_id"] or not relation["evidence_ids"]:
                skipped["scope_or_evidence"] += 1
                continue
            kind = relation["relation_type"]
            start, end = (relation[f"valid_{k}_unix_seconds"] for k in ("from", "to"))
            snapshot = None
            snapshot_us = None
            if a == b:
                skipped["self_relation"] += 1
                continue
            if folder == trace:
                if src["group_id"] != dst["group_id"] or start is None:
                    raise ValueError("trace edge has invalid scope")
                snapshot = int(last[index[src["group_id"]]])
                if start > snapshot:
                    raise ValueError("relation starts after trace snapshot")
                layer = "trace_event"
            elif src["source"] == BORG_SOURCE and kind == "scheduled_on" and start is not None:
                tick = start - LEGACY_EPOCH
                end_tick = end - LEGACY_EPOCH if end is not None else None
                if not (
                    tick == BORG_CUTOFF_US
                    or (end_tick is not None and tick <= BORG_CUTOFF_US < end_tick)
                ):
                    skipped["borg_not_proven_at_snapshot"] += 1
                    continue
                snapshot_us = TRACE_EPOCH * 1_000_000 + BORG_CUTOFF_US
                snapshot = snapshot_us // 1_000_000
                start = (TRACE_EPOCH * 1_000_000 + tick) if tick else None
                end = (TRACE_EPOCH * 1_000_000 + end_tick) if end_tick is not None else None
                layer = "borg_snapshot"
            elif (
                frozen
                and folder.name == "telemetry-supplement-v1"
                and kind in {"declares", "declared_depends_on"}
                and start is None
                and end is None
                and src["group_id"] == dst["group_id"]
            ):
                layer = "static_declarative"
            elif (
                kind == "declares"
                and start is None
                and end is None
                and src["representation"].startswith("declarative_")
                and dst["representation"].startswith("declarative_")
                and src["group_id"] == dst["group_id"]
            ):
                layer = "static_declarative"
            elif (
                src["source"] == "local-runtime-captures"
                and start is not None
                and src["group_id"] == dst["group_id"]
                and src["deployment_id"] == relation["deployment_id"]
                and src["deployment_id"] is not None
                and end == start
            ):
                snapshot = start
                layer = "capture_event"
            else:
                skipped["unaligned_capture_relation"] += 1
                continue
            time_unit = 1 if layer == "borg_snapshot" else 1_000_000
            edges.append(
                dict(
                    source_index=a,
                    target_index=b,
                    split=src["split"],
                    layer=layer,
                    snapshot_unix_us=snapshot_us
                    if snapshot_us
                    else snapshot * 1_000_000
                    if snapshot is not None
                    else None,
                    valid_from_unix_us=start * time_unit if start is not None else None,
                    valid_to_unix_us=end * time_unit if end is not None else None,
                    relation_type=kind,
                    relation_id=relation["relation_id"],
                    evidence_ids=relation["evidence_ids"],
                    provenance=relation["provenance"],
                )
            )
    adjacency = {(r["source_index"], r["target_index"]) for r in edges}
    structure = np.zeros((n, 2), dtype=np.float32)
    for a, b in adjacency:
        structure[a, 0] += 1
        structure[b, 1] += 1
    connected = structure.any(axis=1)
    has_time = timed_count != 0
    duration = np.zeros(n, dtype=np.float32)
    duration[has_time] = np.log1p(last[has_time] - first[has_time])
    snapshot_age = np.full(n, np.nan, dtype=np.float32)
    for i, row in enumerate(metadata):
        if not has_time[i]:
            continue
        if row["source"] == BORG_SOURCE:
            snapshot_age[i] = TRACE_EPOCH + BORG_CUTOFF_US / 1e6 - last[i]
        elif row["source"] == "re2":
            snapshot_age[i] = last[index[row["group_id"]]] - last[i]
    temporal = np.column_stack(
        (
            np.log1p(timed_count),
            duration,
            np.log1p(np.nan_to_num(freshness, nan=0)),
            np.log1p(np.nan_to_num(snapshot_age, nan=0)),
        )
    ).astype(np.float32)
    presence = np.column_stack((masks, has_time, np.isfinite(freshness), np.isfinite(snapshot_age)))
    numeric = sums / np.maximum(counts, 1).astype(np.float32)
    available = presence.any(axis=1) | text.any(axis=1) | connected
    for i, row in enumerate(metadata):
        row.pop("attributes")
        row.pop("display_name")
        row["class_id"] = ontology[row["target"]]
        row["feature_available"] = bool(available[i])
        row["independent_identity"] = (
            row["identity_resolution_status"] in INDEPENDENT_IDENTITY_STATUSES
        )
    coverage = defaultdict(list)
    for row in metadata:
        if row["feature_available"]:
            coverage[row["target"], row["split"]].append(row)
    eligible = []
    per_class = []
    for name in ontology:
        support = {}
        for split in partitions:
            group = coverage[name, split]
            support[split] = dict(
                nodes=len(group),
                groups=len({r["group_id"] for r in group}),
                sources=sorted({r["source"] for r in group}),
            )
        if not unlocked_test:
            train, val = (support[s] for s in SPLITS)
            if (
                train["nodes"] >= 3
                and train["groups"] >= 2
                and val["nodes"] >= 2
                and val["groups"] >= 1
            ):
                eligible.append(name)
        per_class.append(dict(entity_type=name, **support))
    pq.write_table(pa.Table.from_pylist(metadata), output / "nodes.parquet")
    pq.write_table(
        pa.Table.from_pylist(
            sorted(edges, key=lambda r: (r["source_index"], r["target_index"], r["relation_id"]))
        ),
        output / "adjacency.parquet",
    )
    np.savez(
        output / "features.npz",
        numeric=numeric,
        text=text,
        masks=presence,
        temporal=temporal,
        structural=np.log1p(structure),
    )
    metrics = {}
    for split in partitions:
        ids = [i for i, row in enumerate(metadata) if row["split"] == split]
        offset = ids[0]
        pairs = [(a - offset, b - offset) for a, b in adjacency if metadata[a]["split"] == split]
        metrics[split] = connectivity(len(ids), pairs)
        metrics[split]["edges_by_layer"] = dict(
            Counter(r["layer"] for r in edges if r["split"] == split)
        )
    dump(
        output / "graph.json",
        dict(
            connectivity=metrics,
            edge_records=len(edges),
            skipped=skipped,
            feature_classes=sum(
                bool(coverage[name, "train"] or coverage[name, "validation"]) for name in ontology
            ),
            eligible_classes=eligible,
            per_class=per_class,
            numeric_fields=keys,
            temporal_fields=[
                "log_timed_count",
                "log_observed_duration",
                "log_measurement_age",
                "log_snapshot_age",
            ],
            borg_snapshot_trace_us=BORG_CUTOFF_US,
            text_features="hashed operation and declarative resource-name tokens",
            trace_snapshot="last observed span completion in each capture-scoped trace",
            split_policy="sealed Test only"
            if unlocked_test
            else "V3 split preserved; RE2 Train Ticket held out from training",
        ),
    )
    if frozen:
        dataset_counts = Counter((r["target"], r["split"]) for r in metadata)
        for r, source_row in zip(
            per_class, (r for r in coverage_rows if r["entity_type"] in ontology)
        ):
            for split in partitions:
                r[split]["records"] = dataset_counts[r["entity_type"], split]
            r["test_locked"] = int(source_row["test"])
        dump(
            output / "frozen-support.json",
            dict(
                classes=per_class,
                source_manifest=freeze,
                class_mapping=ontology,
                test_policy="authorized Test evaluation"
                if unlocked_test
                else "locked; no Test features, edges or targets exported",
            ),
        )
    return metadata
