"""Train a feature-only RCAEval root-candidate ranker on Train/Validation."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data/processed/gnn12-full-cohort-v1"
DEFAULT_LABELS = ROOT / "results/gnn2-root-label-reconciliation-v1"
DEFAULT_OUTPUT = ROOT / "results/gnn2-feature-ranker-v1"
METRIC_FIELDS = ("cpu", "mem", "workload", "error", "latency-50", "latency-90")
FEATURE_WIDTH = len(METRIC_FIELDS) * 2 + 2
SPLITS = ("train", "validation")


@dataclass(frozen=True)
class CandidateSet:
    incident_id: str
    split: str
    group_id: str
    entity_ids: tuple[str, ...]
    features: np.ndarray
    target_index: int


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def feature_vector(window: dict[str, Any] | None, cutoff: int) -> np.ndarray:
    if window is None:
        return np.zeros(FEATURE_WIDTH, dtype=np.float32)
    end = int(window["end_unix_seconds"])
    if end > cutoff:
        raise ValueError("Feature window ends after the candidate cutoff")
    values = window.get("values") or []
    if len(values) != len(METRIC_FIELDS):
        raise ValueError("Temporal metric vector has an unexpected width")

    encoded_values = []
    observed = []
    for value in values:
        valid = value is not None and math.isfinite(float(value))
        observed.append(float(valid))
        encoded_values.append(
            math.copysign(math.log1p(abs(float(value))), float(value))
            if valid
            else 0.0
        )
    observation_age = max(0, int(window.get("last_observation_age_seconds") or 0))
    window_age = cutoff - end
    return np.asarray(
        encoded_values
        + observed
        + [math.log1p(observation_age), math.log1p(window_age)],
        dtype=np.float32,
    )


def build_candidate_sets(
    labels: list[dict[str, str]],
    candidates: list[dict[str, Any]],
    windows: list[dict[str, Any]],
) -> list[CandidateSet]:
    label_by_key = {(row["incident_id"], row["entity_id"]): row for row in labels}
    candidate_by_key = {
        (row["incident_id"], row["entity_id"]): row for row in candidates
    }
    if len(label_by_key) != len(labels) or len(candidate_by_key) != len(candidates):
        raise ValueError("Duplicate incident/candidate identity")
    if set(label_by_key) != set(candidate_by_key):
        raise ValueError("Exact source-label and candidate inventories differ")

    windows_by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in windows:
        key = (row["incident_id"], row["entity_id"])
        if key in candidate_by_key:
            windows_by_key.setdefault(key, []).append(row)

    records_by_incident: dict[str, list[tuple[dict[str, str], np.ndarray]]] = {}
    for key, label in label_by_key.items():
        candidate = candidate_by_key[key]
        split = label["split"]
        if split not in SPLITS or candidate["split"] != split:
            raise ValueError("Candidate split disagrees with source-label split")
        cutoff = int(label["candidate_cutoff_unix_seconds"])
        if int(candidate["cutoff_unix_seconds"]) != cutoff:
            raise ValueError("Candidate cutoff disagrees with source-label cutoff")
        if label["label_verification"] != "source_ground_truth_exact_mapping":
            raise ValueError("Candidate root label is not source-ground-truth mapped")
        if not label["label_basis"].startswith(
            "RCAEval-RE1-SS cases.root_cause_service;"
        ):
            raise ValueError("Candidate root label has an unexpected source basis")
        if label["negative_scope"] != (
            "non-root Service in complete same-case Service candidate inventory"
        ):
            raise ValueError("Candidate negative scope is not the qualified inventory")

        eligible = [
            row
            for row in windows_by_key.get(key, [])
            if row["split"] == split and int(row["end_unix_seconds"]) <= cutoff
        ]
        if any(row["split"] != split for row in windows_by_key.get(key, [])):
            raise ValueError("Temporal window split disagrees with candidate split")
        latest = max(eligible, key=lambda row: int(row["end_unix_seconds"])) if eligible else None
        vector = feature_vector(latest, cutoff)
        support_value = label["candidate_feature_supported"].lower()
        if support_value not in {"true", "false"}:
            raise ValueError("Candidate feature-support flag is not boolean")
        supported_from_source = support_value == "true"
        if supported_from_source != bool(
            vector[len(METRIC_FIELDS):2 * len(METRIC_FIELDS)].any()
        ):
            raise ValueError("Metric feature support disagrees with source coverage ledger")
        records_by_incident.setdefault(label["incident_id"], []).append((label, vector))

    cases = []
    for incident_id, rows in sorted(records_by_incident.items()):
        splits = {row["split"] for row, _ in rows}
        groups = {row["group_id"] for row, _ in rows}
        if len(splits) != 1 or len(groups) != 1:
            raise ValueError("Candidate set crosses split or source group boundaries")
        ordered = sorted(rows, key=lambda item: item[0]["entity_id"])
        positives = [
            index
            for index, (row, _) in enumerate(ordered)
            if int(row["root_cause_candidate"]) == 1
        ]
        if len(positives) != 1:
            raise ValueError("Each incident must have exactly one source root candidate")
        cases.append(
            CandidateSet(
                incident_id=incident_id,
                split=next(iter(splits)),
                group_id=next(iter(groups)),
                entity_ids=tuple(row["entity_id"] for row, _ in ordered),
                features=np.stack([vector for _, vector in ordered]),
                target_index=positives[0],
            )
        )
    return cases


def fit_normalization(cases: list[CandidateSet]) -> dict[str, list[float]]:
    train_cases = [case for case in cases if case.split == "train"]
    if not train_cases:
        raise ValueError("Cannot fit normalization without Train incidents")
    values = np.concatenate([case.features[:, :6] for case in train_cases])
    masks = np.concatenate([case.features[:, 6:12] for case in train_cases]).astype(bool)
    ages = np.concatenate([case.features[:, 12:14] for case in train_cases])

    value_center = np.zeros(6, dtype=np.float32)
    value_scale = np.ones(6, dtype=np.float32)
    for index in range(6):
        observed = values[:, index][masks[:, index]]
        if observed.size:
            value_center[index] = observed.mean()
            value_scale[index] = max(float(observed.std()), 0.05)
    age_center = ages.mean(axis=0).astype(np.float32)
    age_scale = np.maximum(ages.std(axis=0), 0.05).astype(np.float32)
    return {
        "value_center": value_center.tolist(),
        "value_scale": value_scale.tolist(),
        "age_center": age_center.tolist(),
        "age_scale": age_scale.tolist(),
    }


def normalize_cases(
    cases: list[CandidateSet], normalization: dict[str, list[float]]
) -> list[CandidateSet]:
    center = np.asarray(normalization["value_center"], dtype=np.float32)
    scale = np.asarray(normalization["value_scale"], dtype=np.float32)
    age_center = np.asarray(normalization["age_center"], dtype=np.float32)
    age_scale = np.asarray(normalization["age_scale"], dtype=np.float32)
    normalized = []
    for case in cases:
        features = case.features.copy()
        masks = features[:, 6:12].astype(bool)
        values = np.clip((features[:, :6] - center) / scale, -10, 10)
        features[:, :6] = np.where(masks, values, 0.0)
        features[:, 12:14] = np.clip(
            (features[:, 12:14] - age_center) / age_scale, -10, 10
        )
        normalized.append(
            CandidateSet(
                case.incident_id,
                case.split,
                case.group_id,
                case.entity_ids,
                features,
                case.target_index,
            )
        )
    return normalized


class CandidateScorer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(FEATURE_WIDTH, 32),
            nn.LayerNorm(32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers(features).squeeze(-1)


def metrics_from_ranks(ranks: list[int], candidate_counts: list[int]) -> dict[str, float]:
    if not ranks or len(ranks) != len(candidate_counts):
        raise ValueError("Ranking metrics require aligned non-empty cases")
    return {
        "incidents": float(len(ranks)),
        "hit_at_1": float(np.mean([rank <= 1 for rank in ranks])),
        "hit_at_3": float(np.mean([rank <= 3 for rank in ranks])),
        "hit_at_5": float(np.mean([rank <= 5 for rank in ranks])),
        "mrr": float(np.mean([1.0 / rank for rank in ranks])),
        "ndcg_at_5": float(
            np.mean(
                [1.0 / math.log2(rank + 1) if rank <= 5 else 0.0 for rank in ranks]
            )
        ),
    }


def random_baseline(cases: list[CandidateSet]) -> dict[str, float]:
    counts = [len(case.entity_ids) for case in cases]
    if not counts:
        raise ValueError("Random baseline requires at least one incident")
    expected_rr = [sum(1 / rank for rank in range(1, count + 1)) / count for count in counts]
    expected_ndcg = [
        sum(1 / math.log2(rank + 1) for rank in range(1, min(5, count) + 1)) / count
        for count in counts
    ]
    return {
        "incidents": float(len(counts)),
        "hit_at_1": float(np.mean([1 / count for count in counts])),
        "hit_at_3": float(np.mean([min(3, count) / count for count in counts])),
        "hit_at_5": float(np.mean([min(5, count) / count for count in counts])),
        "mrr": float(np.mean(expected_rr)),
        "ndcg_at_5": float(np.mean(expected_ndcg)),
    }


def evaluate(
    model: CandidateScorer, cases: list[CandidateSet], device: torch.device
) -> tuple[dict[str, float], dict[str, dict[str, float]], list[dict[str, Any]]]:
    if not cases:
        raise ValueError("Cannot evaluate an empty incident split")
    model.eval()
    ranks = []
    candidate_counts = []
    prediction_rows = []
    group_ranks: dict[str, list[int]] = {}
    group_counts: dict[str, list[int]] = {}
    with torch.no_grad():
        for case in cases:
            features = torch.as_tensor(case.features, dtype=torch.float32, device=device)
            scores = model(features).cpu().numpy()
            order = sorted(
                range(len(case.entity_ids)),
                key=lambda index: (-float(scores[index]), case.entity_ids[index]),
            )
            rank = order.index(case.target_index) + 1
            ranks.append(rank)
            candidate_counts.append(len(case.entity_ids))
            group_ranks.setdefault(case.group_id, []).append(rank)
            group_counts.setdefault(case.group_id, []).append(len(case.entity_ids))
            prediction_rows.append(
                {
                    "incident_id": case.incident_id,
                    "group_id": case.group_id,
                    "candidate_count": len(case.entity_ids),
                    "root_rank": rank,
                    "top_candidate_entity_id": case.entity_ids[order[0]],
                    "top1_correct": int(rank == 1),
                }
            )
    per_group = {
        group: metrics_from_ranks(group_ranks[group], group_counts[group])
        for group in sorted(group_ranks)
    }
    return metrics_from_ranks(ranks, candidate_counts), per_group, prediction_rows


def _read_filtered_table(path: Path) -> list[dict[str, Any]]:
    table = pq.read_table(
        path,
        filters=[("split", "in", list(SPLITS))],
    )
    rows = table.to_pylist()
    if any(row["split"] not in SPLITS for row in rows):
        raise ValueError(f"Non-development rows returned by split filter: {path.name}")
    return rows


def load_inputs(
    data_dir: Path, label_dir: Path
) -> tuple[list[CandidateSet], dict[str, Any]]:
    manifest_path = data_dir / "manifest.json"
    data_manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if data_manifest.get("test_access") == (
        "none; source tables were filtered to Train/Validation before row materialization"
    ):
        data_checksums = data_manifest.get("derived_file_checksums", {})
    elif data_manifest.get("stage") == "downstream":
        # The current downstream export stores its Train/Validation-only guarantee
        # and derived-file digests in a separately checksummed research manifest.
        research_path = data_dir / "manifest-research.json"
        expected_research_hash = data_manifest.get("sha256", {}).get(research_path.name)
        if not expected_research_hash or sha256(research_path) != expected_research_hash:
            raise ValueError("Downstream research manifest checksum mismatch")
        research_manifest = json.loads(research_path.read_text(encoding="utf-8-sig"))
        if research_manifest.get("test_access") != "no Test windows or candidates exported":
            raise ValueError("Downstream manifest does not guarantee Test exclusion")
        data_checksums = data_manifest.get("sha256", {})
    else:
        raise ValueError("GNN1/GNN2 source manifest does not guarantee Test exclusion")
    input_files = ("gnn1-temporal-windows.parquet", "gnn2-candidates.parquet")
    for name in input_files:
        expected = data_checksums.get(name)
        if not expected or sha256(data_dir / name) != expected:
            raise ValueError(f"Development input checksum mismatch: {name}")

    label_manifest = json.loads(
        (label_dir / "manifest.json").read_text(encoding="utf-8-sig")
    )
    if label_manifest.get("test_rows_materialized") is not False:
        raise ValueError("Root-label sidecar does not declare Test exclusion")
    label_path = label_dir / "candidate-root-labels.csv"
    expected_label_hash = label_manifest.get("outputs", {}).get(label_path.name)
    if not expected_label_hash or sha256(label_path) != expected_label_hash:
        raise ValueError("Exact root-label sidecar checksum mismatch")
    with label_path.open("r", encoding="utf-8", newline="") as stream:
        labels = list(csv.DictReader(stream))
    if any(row["split"] not in SPLITS for row in labels):
        raise ValueError("Root-label sidecar contains a non-development split")

    candidates = _read_filtered_table(data_dir / "gnn2-candidates.parquet")
    windows = _read_filtered_table(data_dir / "gnn1-temporal-windows.parquet")
    cases = build_candidate_sets(labels, candidates, windows)
    group_sets = {
        split: {case.group_id for case in cases if case.split == split}
        for split in SPLITS
    }
    if not group_sets["train"] or not group_sets["validation"]:
        raise ValueError("Train and Validation must both contain candidate groups")
    if group_sets["train"] & group_sets["validation"]:
        raise ValueError("Train and Validation candidate groups overlap")
    split_coverage = label_manifest["split_coverage"]
    for split in SPLITS:
        selected = [case for case in cases if case.split == split]
        declared = split_coverage[split]
        candidate_count = sum(len(case.entity_ids) for case in selected)
        if (
            len(selected) != declared["incidents"]
            or len(group_sets[split]) != declared["groups"]
            or candidate_count != declared["candidate_rows"]
        ):
            raise ValueError(f"{split} candidate coverage disagrees with source manifest")
    audit = {
        "status": "WEAK-DEVELOPMENT-ONLY",
        "task": "feature-only ranking of exact RCAEval RE1-SS root-cause Service candidates",
        "label_basis": label_manifest["source_ground_truth"]["field"],
        "source_revision": label_manifest["source_ground_truth"]["source_revision"],
        "negative_scope": (
            "non-root Service in the complete exact same-case candidate inventory"
        ),
        "candidates_by_split": {
            split: {
                "incidents": sum(case.split == split for case in cases),
                "groups": len(group_sets[split]),
                "candidate_rows": sum(
                    len(case.entity_ids) for case in cases if case.split == split
                ),
                "featureless_candidates": sum(
                    int(
                        np.count_nonzero(
                            ~case.features[:, 6:12].astype(bool).any(axis=1)
                        )
                    )
                    for case in cases
                    if case.split == split
                ),
            }
            for split in SPLITS
        },
        "application_families_by_split": {
            split: sorted(
                {
                    row["application_family"]
                    for row in labels
                    if row["split"] == split and row["application_family"]
                }
            )
            for split in SPLITS
        },
        "train_validation_group_overlap": 0,
        "metric_fields": list(METRIC_FIELDS),
        "input_feature_width": FEATURE_WIDTH,
        "data_manifest_sha256": sha256(data_dir / "manifest.json"),
        "root_label_manifest_sha256": sha256(label_dir / "manifest.json"),
        "test_access": "none; parquet reads filtered to Train/Validation",
    }
    return cases, audit


def train_seed(
    train_cases: list[CandidateSet],
    validation_cases: list[CandidateSet],
    seed: int,
    epochs: int,
    patience: int,
    device: torch.device,
) -> tuple[CandidateScorer, dict[str, Any], list[dict[str, Any]]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = CandidateScorer().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    train_tensors = [
        (
            torch.as_tensor(case.features, dtype=torch.float32, device=device),
            torch.tensor([case.target_index], dtype=torch.long, device=device),
        )
        for case in train_cases
    ]
    history = []
    best_mrr = -1.0
    best_epoch = 0
    best_state = None
    best_validation = None
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        losses = [
            F.cross_entropy(model(features).unsqueeze(0), target)
            for features, target in train_tensors
        ]
        loss = torch.stack(losses).mean()
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite GNN2 ranker loss at seed {seed}, epoch {epoch}")
        loss.backward()
        optimizer.step()

        metrics, _, _ = evaluate(model, validation_cases, device)
        history.append(
            {
                "epoch": epoch,
                "optimizer_steps": epoch,
                "train_loss": float(loss.detach().cpu()),
                "validation": metrics,
            }
        )
        if metrics["mrr"] > best_mrr:
            best_mrr = metrics["mrr"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            best_validation = metrics
        if epoch - best_epoch >= patience:
            break
    if best_state is None or best_validation is None:
        raise RuntimeError(f"No best checkpoint produced for seed {seed}")
    model.load_state_dict(best_state)
    return model, {
        "seed": seed,
        "best_epoch": best_epoch,
        "optimizer_steps": len(history),
        "checkpoint_selection": "highest Validation MRR",
        "validation": best_validation,
    }, history


def run(
    data_dir: Path,
    label_dir: Path,
    output: Path,
    seeds: tuple[int, ...] = (1305, 1306),
    epochs: int = 100,
    patience: int = 12,
    device_name: str = "cpu",
) -> None:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing run: {output}")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Provide one or more distinct training seeds")
    if epochs < 1 or patience < 1:
        raise ValueError("Epochs and patience must be positive")
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.set_num_threads(2)

    cases, audit = load_inputs(data_dir, label_dir)
    train_cases = [case for case in cases if case.split == "train"]
    validation_cases = [case for case in cases if case.split == "validation"]
    normalization = fit_normalization(cases)
    normalized_cases = normalize_cases(cases, normalization)
    train_cases = [case for case in normalized_cases if case.split == "train"]
    validation_cases = [case for case in normalized_cases if case.split == "validation"]
    output.mkdir(parents=True, exist_ok=False)

    protocol = {
        "artifact": "LogRCA GNN2 feature-only root-candidate ranking",
        "status": audit["status"],
        "model": "shared MLP candidate scorer with per-incident listwise cross entropy",
        "graph_message_passing": False,
        "features": (
            "six pre-cutoff temporal metric values, observation masks, log observation age, "
            "and log age of the latest window; no IDs, names, labels, or group fields"
        ),
        "normalization": "fit on Train candidate values only",
        "seeds": list(seeds),
        "max_epochs": epochs,
        "early_stopping_patience": patience,
        "selection": "highest Validation MRR per seed",
        "validation_caveat": (
            "Validation is reused for checkpoint selection; four groups from one application "
            "family do not establish independent application/deployment generalization."
        ),
        "metrics": ["Hit@1", "Hit@3", "Hit@5", "MRR", "NDCG@5"],
        "audit": audit,
    }
    (output / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    results = {}
    history_by_seed = {}
    predictions = []
    random_baseline_metrics = random_baseline(validation_cases)
    for seed in seeds:
        model, summary, history = train_seed(
            train_cases, validation_cases, seed, epochs, patience, device
        )
        metrics, by_group, rows = evaluate(model, validation_cases, device)
        summary["validation"] = metrics
        summary["validation_by_group"] = by_group
        results[str(seed)] = summary
        history_by_seed[str(seed)] = history
        predictions.extend({"seed": seed, **row} for row in rows)
        torch.save(
            {
                "model": model.state_dict(),
                "normalization": normalization,
                "seed": seed,
                "input_width": FEATURE_WIDTH,
                "feature_fields": list(METRIC_FIELDS),
                "data_manifest_sha256": audit["data_manifest_sha256"],
                "root_label_manifest_sha256": audit["root_label_manifest_sha256"],
            },
            output / f"feature-ranker-seed{seed}.pt",
        )
    (output / "metrics.json").write_text(
        json.dumps(
            {
                "validation_random_baseline": random_baseline_metrics,
                "validation_by_seed": results,
                "test_access": audit["test_access"],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (output / "history.json").write_text(
        json.dumps(history_by_seed, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with (output / "validation-predictions.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    manifest = {
        "sha256": {
            path.name: sha256(path)
            for path in sorted(output.iterdir())
            if path.is_file()
        }
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    for seed, result in results.items():
        print(
            f"seed {seed}: Validation MRR={result['validation']['mrr']:.4f}, "
            f"Hit@1={result['validation']['hit_at_1']:.4f}, "
            f"steps={result['optimizer_steps']}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1305, 1306])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    run(
        args.data,
        args.labels,
        args.output,
        tuple(args.seeds),
        args.epochs,
        args.patience,
        args.device,
    )


if __name__ == "__main__":
    main()
