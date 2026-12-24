from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from logrca.preprocessing.gnn0_tensorize import verify_training_bundle_outputs

TENSOR_BUNDLE_NAME = "gnn0-dev-tensors-v8"
TRAINING_RESULT_NAME = "gnn0-development-v8"
OUTPUT_DIR_NAME = "gnn0-feature-signature-audit-v8"
PRESENCE_THRESHOLD = 0.99
ABSENCE_THRESHOLD = 0.01
DEVELOPMENT_SPLITS = ("train", "validation")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _feature_presence_rates(
    class_names: np.ndarray,
    split_names: np.ndarray,
    field_presence: np.ndarray,
    classes: list[str],
    feature_names: list[str],
) -> dict[str, dict[str, dict[str, list[str]]]]:
    class_names = np.asarray(class_names, dtype=object)
    split_names = np.asarray(split_names, dtype=object)
    field_presence = np.asarray(field_presence, dtype=bool)
    if (
        class_names.ndim != 1
        or split_names.ndim != 1
        or len(class_names) != len(split_names)
        or field_presence.shape != (len(class_names), len(feature_names))
    ):
        raise ValueError("feature presence audit arrays have inconsistent dimensions")
    if set(split_names.tolist()) - set(DEVELOPMENT_SPLITS):
        raise ValueError("feature presence audit accepts Train/Validation only")
    if len(set(classes)) != len(classes) or len(set(feature_names)) != len(feature_names):
        raise ValueError("class and feature names must be unique")

    audit: dict[str, dict[str, dict[str, list[str]]]] = {}
    for split in DEVELOPMENT_SPLITS:
        split_mask = split_names == split
        rates: dict[str, np.ndarray] = {}
        for class_name in classes:
            class_mask = split_mask & (class_names == class_name)
            if class_mask.any():
                rates[class_name] = field_presence[class_mask].mean(axis=0)

        exclusive: dict[str, list[str]] = {class_name: [] for class_name in classes}
        for feature_index, feature_name in enumerate(feature_names):
            for class_name, class_rates in rates.items():
                other_rates = [
                    other_rates[feature_index]
                    for other_name, other_rates in rates.items()
                    if other_name != class_name
                ]
                if (
                    class_rates[feature_index] >= PRESENCE_THRESHOLD
                    and other_rates
                    and all(rate <= ABSENCE_THRESHOLD for rate in other_rates)
                ):
                    exclusive[class_name].append(feature_name)
        audit[split] = {"exclusive_features_at_99_1_percent": exclusive}
    return audit


def build_report(
    bundle_path: Path,
    tensor_bundle_name: str = TENSOR_BUNDLE_NAME,
    training_result_name: str = TRAINING_RESULT_NAME,
) -> dict[str, Any]:
    tensor_manifest = json.loads(
        (bundle_path / "dataset_manifest.json").read_text(encoding="utf-8")
    )
    metrics = verify_training_bundle_outputs(
        bundle_path, tensor_manifest["dataset_id"]
    )
    feature_names = json.loads(
        (bundle_path / "feature-spec.json").read_text(encoding="utf-8")
    )["feature_names"]
    feature_table = pq.read_table(
        bundle_path / "features.parquet",
        columns=[
            "entity_id",
            "split",
            "feature_value_mask",
            "feature_state_counts",
        ],
    )
    target_table = pq.read_table(
        bundle_path / "targets.parquet",
        columns=["entity_id", "split", "class_name"],
    )
    if (
        feature_table.num_rows != target_table.num_rows
        or feature_table["entity_id"].to_pylist()
        != target_table["entity_id"].to_pylist()
        or feature_table["split"].to_pylist()
        != target_table["split"].to_pylist()
    ):
        raise ValueError("feature and target rows are not aligned")

    row_count = feature_table.num_rows
    feature_masks = np.asarray(
        feature_table["feature_value_mask"]
        .combine_chunks()
        .values.to_numpy(zero_copy_only=False),
        dtype=bool,
    ).reshape(row_count, len(feature_names), 2)
    state_counts = np.asarray(
        feature_table["feature_state_counts"]
        .combine_chunks()
        .values.to_numpy(zero_copy_only=False),
        dtype=np.uint32,
    ).reshape(row_count, len(feature_names), 4)
    field_presence = feature_masks.any(axis=2) | (state_counts.sum(axis=2) > 0)
    class_names = target_table["class_name"].to_numpy(zero_copy_only=False)
    split_names = feature_table["split"].to_numpy(zero_copy_only=False)
    config_path = ROOT / "results" / training_result_name / "config.json"
    run_manifest_path = ROOT / "results" / training_result_name / "run_manifest.json"
    training_config = json.loads(config_path.read_text(encoding="utf-8"))
    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    if training_config.get("dataset") != tensor_bundle_name:
        raise ValueError("training result references a different tensor bundle")
    expected_inputs = {
        "dataset_manifest.json": _sha256_file(
            bundle_path / "dataset_manifest.json"
        ),
        **{
            filename: checksum
            for filename, checksum in tensor_manifest["output_sha256"].items()
            if filename != "metrics.json"
        },
    }
    if run_manifest.get("source_checksums") != expected_inputs:
        raise ValueError("training run input checksums differ from the tensor bundle")
    classes = training_config["class_selection"]["selected_classes"]
    selected_rows = np.isin(class_names, classes) & field_presence.any(axis=1)
    signatures = _feature_presence_rates(
        class_names[selected_rows],
        split_names[selected_rows],
        field_presence[selected_rows],
        classes,
        feature_names,
    )
    class_rows = {
        split: {
            class_name: int(
                np.count_nonzero((split_names == split) & (class_names == class_name))
            )
            for class_name in classes
        }
        for split in DEVELOPMENT_SPLITS
    }
    train_signature = signatures["train"]["exclusive_features_at_99_1_percent"]
    feature_index = {
        feature_name: index for index, feature_name in enumerate(feature_names)
    }
    train_signature_indices = {
        class_name: [feature_index[name] for name in train_signature[class_name]]
        for class_name in classes
    }
    validation_mask = selected_rows & (split_names == "validation")
    validation_presence = field_presence[validation_mask]
    validation_classes = class_names[validation_mask]
    predicted = []
    for row in validation_presence:
        active = [
            class_name
            for class_name in classes
            if any(row[index] for index in train_signature_indices[class_name])
        ]
        predicted.append(active[0] if len(active) == 1 else "abstain")
    prediction_array = np.asarray(predicted, dtype=object)
    class_metrics = {
        class_name: {
            "rows": int(np.count_nonzero(validation_classes == class_name)),
            "correct": int(
                np.count_nonzero(
                    (validation_classes == class_name)
                    & (prediction_array == class_name)
                )
            ),
        }
        for class_name in classes
    }
    signature_baseline = {
        "derivation_split": "train",
        "evaluation_split": "validation",
        "correct": int(np.count_nonzero(prediction_array == validation_classes)),
        "rows": int(len(validation_classes)),
        "abstained_or_ambiguous": int(
            np.count_nonzero(prediction_array == "abstain")
        ),
        "accuracy": float(np.mean(prediction_array == validation_classes)),
        "per_class": class_metrics,
    }
    audit_version = tensor_bundle_name.rsplit("-", 1)[-1]
    return {
        "dataset_id": f"LogRCA-GNN0-feature-signature-audit-{audit_version}",
        "source_tensor_bundle": tensor_bundle_name,
        "training_result": training_result_name,
        "test_access": "none; only verified Train/Validation tensor outputs were read",
        "source_files_scanned": False,
        "thresholds": {
            "feature_presence": PRESENCE_THRESHOLD,
            "other_class_feature_absence": ABSENCE_THRESHOLD,
        },
        "counts": {
            "train_rows": metrics["counts"]["train_entities"],
            "validation_rows": metrics["counts"]["validation_entities"],
            "test_rows": 0,
            "ontology_classes": len(set(class_names.tolist())),
            "signature_audited_classes": len(classes),
            "features": len(feature_names),
        },
        "selected_classes": classes,
        "rows_by_class_and_split": class_rows,
        "exclusive_features_by_split": signatures,
        "train_derived_signature_baseline": signature_baseline,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit Train-derived feature-presence signatures."
    )
    parser.add_argument("--tensor-bundle", default=TENSOR_BUNDLE_NAME)
    parser.add_argument("--training-result", default=TRAINING_RESULT_NAME)
    parser.add_argument("--output-dir", default=OUTPUT_DIR_NAME)
    args = parser.parse_args()
    bundle_path = ROOT / "data" / "processed" / args.tensor_bundle
    output_path = ROOT / "results" / args.output_dir
    staging_path = output_path.with_name(output_path.name + ".staging")
    if output_path.exists() or staging_path.exists():
        raise FileExistsError(
            f"refusing to overwrite feature signature audit: "
            f"{output_path if output_path.exists() else staging_path}"
        )

    report = build_report(
        bundle_path,
        tensor_bundle_name=args.tensor_bundle,
        training_result_name=args.training_result,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    staging_path.mkdir()
    try:
        report_path = staging_path / "report.json"
        report_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        manifest = {
            "dataset_id": report["dataset_id"],
            "source_tensor_bundle": args.tensor_bundle,
            "training_result": args.training_result,
            "source_tensor_manifest_sha256": _sha256_file(
                bundle_path / "dataset_manifest.json"
            ),
            "source_tensor_output_sha256": json.loads(
                (bundle_path / "dataset_manifest.json").read_text(encoding="utf-8")
            )["output_sha256"],
            "training_run_manifest_sha256": _sha256_file(
                ROOT / "results" / args.training_result / "run_manifest.json"
            ),
            "report_sha256": _sha256_file(report_path),
        }
        (staging_path / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        staging_path.replace(output_path)
    except Exception:
        if staging_path.exists():
            shutil.rmtree(staging_path)
        raise
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
