"""Compare a fixed-order CNN ranker with matched GATv2/MLP DKG controls."""
from __future__ import annotations

import csv
import hashlib
import json
import argparse
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "results/gnn2-dkg-26-proxy-ranker-gnn0-context-v1"


def sha(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    from train_gnn2_dkg_26_proxy import RankCase, train_ranker

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    source = args.source
    out = args.output or source / "cnn-late-fusion-v1"
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite immutable output: {out}")
    report = json.loads((source / "report.json").read_bytes())
    adapter_report = json.loads((ROOT / report["gnn0_source"]["run"] / "report.json").read_bytes())
    if report["training_authorized"] is not False or report["test_materialized"] is not False:
        raise ValueError("Expected a Train/Validation-only proxy development cohort")
    class_count = len(adapter_report["classes"])
    if class_count != 26:
        raise ValueError("Expected the frozen 26-class-minus-Host class order")
    payload = torch.load(source / "rank-cases.pt", map_location="cpu", weights_only=True)

    def materialize(split):
        return [RankCase(
            group_id=row["group_id"], split=split,
            candidate_ids=tuple(row["candidate_ids"]),
            candidate_classes=tuple(row["candidate_classes"]),
            features=row["features"], edge_index=row["edge_index"],
            root_index=int(row["root_index"]),
        ) for row in payload[split]]

    train_cases = materialize("train")
    validation_cases = materialize("validation")
    if {x.group_id for x in train_cases} & {x.group_id for x in validation_cases}:
        raise ValueError("Train/Validation group overlap in ranking cases")
    out.mkdir(parents=True)
    cnn, predictions, _ = train_ranker(
        train_cases, validation_cases, (1305, 1306, 1307), 42, 12,
        torch.device("cpu"), out, architecture="cnn", name="root-cnn-late-fusion",
    )
    with (out / "validation-predictions.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    comparison = {
        "cohort": report["records_by_split"],
        "candidates_per_incident": report["candidate_count_mean_by_split"],
        "validation": {
            "GNN2_GATv2_with_GNN0_probabilities": report["gnn2_validation_by_seed"],
            "matched_feature_MLP_with_GNN0_probabilities": report["feature_only_mlp_control_by_seed"],
            "CNN_late_fusion_with_GNN0_probabilities": cnn,
        },
    }
    output_report = {
        "artifact": "GNN2 CNN late-fusion proxy comparison",
        "status": "WEAK-DEVELOPMENT-ONLY",
        "method_scope": "Task-specific GNN2 candidate-ranking CNN, not the full multi-head P3 system.",
        "input_contract": "GNN1 OOF fault score + GNN0 26-class probability vector in frozen class order + DKG indegree/outdegree.",
        "cnn_contract": "Two Conv1d layers over the fixed sorted class-score vector; scalar GNN1 and DKG degree inputs are concatenated after pooling.",
        "class_order": adapter_report["classes"],
        "label_status": report["label_status"],
        "selection": "Best Validation MRR; proxy development only; Validation is not an untouched final estimate.",
        "seeds": [1305, 1306, 1307],
        "maximum_epochs": 42,
        "patience": 12,
        "comparison": comparison,
        "source_report_sha256": sha(source / "report.json"),
        "rank_cases_sha256": sha(source / "rank-cases.pt"),
        "test_materialized": False,
        "limitations": [
            "Root targets remain sandbox injection proxies awaiting independent causal adjudication.",
            "The CNN assumes neighboring class indices have useful structure; sorted class names do not establish such a relation.",
            "The result compares a CNN GNN2 ranking head with matched GATv2 and Dense/MLP heads, not full P2 joint multi-task fine-tuning or full P3 task-head fusion.",
            "GNN0 telemetry class adapter validation macro-F1 is low; the DKG source-confirmed class remains the safer context when available."
        ],
    }
    (out / "report.json").write_text(json.dumps(output_report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(out),
        "validation_hit_at_1_by_seed": {k: v["validation"]["hit_at_1"] for k, v in cnn.items()},
        "validation_mrr_by_seed": {k: v["validation"]["mrr"] for k, v in cnn.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
