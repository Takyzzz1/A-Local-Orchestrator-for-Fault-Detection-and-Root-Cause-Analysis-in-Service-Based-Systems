"""Integrity and leakage checks for the recovered COHORT-26R inputs."""

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import pytest

from audit_gnn0_bundle_family_cv import family
from audit_gnn0_normalized_group_key_cv import norm_group
from train_gnn0_dkg_telemetry_adapter import row_features

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "results/gnn012-common-dkg-26r-v1"


@pytest.fixture(scope="module")
def rows():
    with (DATASET / "entity-histories.jsonl").open(encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def test_recovery_hashes():
    with (ROOT / "runs/rebuild/COHORT_SHA256.csv").open(newline="") as source:
        for record in csv.DictReader(source):
            artifact = DATASET / record["file"]
            assert hashlib.sha256(artifact.read_bytes()).hexdigest() == record["sha256"]


def test_cohort_scope_and_cutoff(rows):
    manifest = json.loads((DATASET / "shared-dataset-manifest.json").read_text())
    keys = {(r["split"], r["group_id"], r["target_entity_id"], r["prediction_time"]) for r in rows}
    assert len(rows) == len(keys) == 1400
    assert {r["target_entity_class"] for r in rows} == set(manifest["class_scope"])
    assert len(manifest["class_scope"]) == 26
    for row in rows:
        assert len(row["windows"]) == 3
        assert all(window["cutoff"] <= row["prediction_time"] for window in row["windows"])


def test_scenario_keys_are_nested_in_families(rows):
    key_families = defaultdict(set)
    for row in rows:
        key_families[norm_group(row["group_id"])].add(family(row["source_bundle"]))
    assert len(key_families) == 243
    assert all(len(families) == 1 for families in key_families.values())
    assert len(set.union(*key_families.values())) == 15


def test_ambiguous_kind_telemetry(rows):
    signatures = defaultdict(set)
    for row in rows:
        signatures[row["target_entity_class"]].add(tuple(row_features(row)))
    assert signatures["Application"] == signatures["Certificate"] == signatures["Task"]
    assert signatures["Container"] == signatures["CronJob"] == signatures["Job"]
    assert len(signatures["Application"]) == 45
    assert len(signatures["Container"]) == 18
    assert signatures["Application"].isdisjoint(signatures["Container"])


def test_review_status(rows):
    with (DATASET / "label-review.csv").open(encoding="utf-8", newline="") as source:
        reviews = list(csv.DictReader(source))
    assert len(reviews) == len(rows)
    assert {review["independent_review"] for review in reviews} == {"pending"}
    assert not any(review["reviewer_id"] or review["decision"] for review in reviews)
