from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from logrca.adapters.rcaeval_re1ss import build_dataset, verify_dataset
from logrca.adapters.kubeobjects import (
    build_dataset as build_kubeobjects_dataset,
    verify_dataset as verify_kubeobjects_dataset,
)
from logrca.adapters.google_clusterdata_2011_2 import (
    build_dataset as build_google_clusterdata_dataset,
    verify_dataset as verify_google_clusterdata_dataset,
)
from logrca.adapters.google_clusterdata_2011_2_tasks import (
    INTERVAL_OUTPUT_DIR_NAME as GOOGLE_TASK_INTERVAL_BUNDLE,
    build_dataset as build_google_clusterdata_tasks_dataset,
    verify_dataset as verify_google_clusterdata_tasks_dataset,
)
from logrca.adapters.local_runtime_captures import (
    build_dataset as build_local_runtime_captures_dataset,
    stage_captures as stage_local_runtime_captures,
    verify_dataset as verify_local_runtime_captures_dataset,
)
from logrca.adapters.unified_dataset import (
    build_dataset as build_unified_dataset,
    verify_dataset as verify_unified_dataset,
)
from logrca.preprocessing.gnn0_tensorize import (
    OUTPUT_DIR_NAME_V5 as GNN0_TENSOR_V5,
    OUTPUT_DIR_NAME_V6 as GNN0_TENSOR_V6,
    OUTPUT_DIR_NAME_V7 as GNN0_TENSOR_V7,
    OUTPUT_DIR_NAME_V8 as GNN0_TENSOR_V8,
    build_dataset as build_gnn0_tensors,
    verify_dataset as verify_gnn0_tensors,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="LogRCA research project commands.")
    parser.add_argument(
        "command",
        choices=(
            "build-rcaeval",
            "verify-dataset",
            "build-kubeobjects",
            "verify-kubeobjects",
            "build-kubeobjects-expanded",
            "verify-kubeobjects-expanded",
            "build-kubeobjects-expanded-v2",
            "verify-kubeobjects-expanded-v2",
            "build-kubeobjects-expanded-v3",
            "verify-kubeobjects-expanded-v3",
            "build-kubeobjects-expanded-v4",
            "verify-kubeobjects-expanded-v4",
            "build-kubeobjects-expanded-v5",
            "verify-kubeobjects-expanded-v5",
            "build-kubeobjects-expanded-v6",
            "verify-kubeobjects-expanded-v6",
            "build-google-clusterdata-2011-2",
            "verify-google-clusterdata-2011-2",
            "build-google-clusterdata-2011-2-tasks",
            "verify-google-clusterdata-2011-2-tasks",
            "build-google-clusterdata-2011-2-task-intervals",
            "verify-google-clusterdata-2011-2-task-intervals",
            "stage-local-runtime-captures",
            "build-local-runtime-captures",
            "verify-local-runtime-captures",
            "build-unified-dataset",
            "verify-unified-dataset",
            "verify-unified-v1",
            "build-unified-v3",
            "verify-unified-v3",
            "build-unified-v4",
            "verify-unified-v4",
            "build-unified-v5",
            "verify-unified-v5",
            "build-gnn0-tensors-v5",
            "verify-gnn0-tensors-v5",
            "build-unified-v6",
            "verify-unified-v6",
            "build-gnn0-tensors-v6",
            "verify-gnn0-tensors-v6",
            "build-unified-v7",
            "verify-unified-v7",
            "build-gnn0-tensors-v7",
            "verify-gnn0-tensors-v7",
            "build-unified-v8",
            "verify-unified-v8",
            "build-gnn0-tensors-v8",
            "verify-gnn0-tensors-v8",
            "train-gnn0-development",
            "train-gnn0-development-v5",
            "train-gnn0-development-v6",
            "train-gnn0-development-v7",
            "train-gnn0-development-v8",
        ),
    )
    parser.add_argument("--source-root", type=Path)
    args = parser.parse_args()
    dataset_path = ROOT / "data" / "processed" / "rcaeval-re1-ss"
    if args.command == "build-rcaeval":
        dataset_path = build_dataset(ROOT)
        result = verify_dataset(dataset_path)
    elif args.command == "build-kubeobjects":
        dataset_path = build_kubeobjects_dataset(ROOT)
        result = verify_kubeobjects_dataset(dataset_path)
    elif args.command == "build-kubeobjects-expanded":
        dataset_path = build_kubeobjects_dataset(
            ROOT, output_dir_name="kubeobjects-expanded"
        )
        result = verify_kubeobjects_dataset(dataset_path)
    elif args.command == "build-kubeobjects-expanded-v2":
        dataset_path = build_kubeobjects_dataset(
            ROOT, output_dir_name="kubeobjects-expanded-v2"
        )
        result = verify_kubeobjects_dataset(dataset_path)
    elif args.command == "build-kubeobjects-expanded-v3":
        dataset_path = build_kubeobjects_dataset(
            ROOT, output_dir_name="kubeobjects-expanded-v3"
        )
        result = verify_kubeobjects_dataset(dataset_path)
    elif args.command == "build-kubeobjects-expanded-v4":
        dataset_path = build_kubeobjects_dataset(
            ROOT, output_dir_name="kubeobjects-expanded-v4"
        )
        result = verify_kubeobjects_dataset(dataset_path)
    elif args.command == "build-kubeobjects-expanded-v5":
        dataset_path = build_kubeobjects_dataset(
            ROOT, output_dir_name="kubeobjects-expanded-v5"
        )
        result = verify_kubeobjects_dataset(dataset_path)
    elif args.command == "build-kubeobjects-expanded-v6":
        dataset_path = build_kubeobjects_dataset(
            ROOT, output_dir_name="kubeobjects-expanded-v6"
        )
        result = verify_kubeobjects_dataset(dataset_path)
    elif args.command == "verify-kubeobjects":
        dataset_path = ROOT / "data" / "processed" / "kubeobjects"
        result = verify_kubeobjects_dataset(dataset_path)
    elif args.command == "verify-kubeobjects-expanded":
        dataset_path = ROOT / "data" / "processed" / "kubeobjects-expanded"
        result = verify_kubeobjects_dataset(dataset_path)
    elif args.command == "verify-kubeobjects-expanded-v2":
        dataset_path = ROOT / "data" / "processed" / "kubeobjects-expanded-v2"
        result = verify_kubeobjects_dataset(dataset_path)
    elif args.command == "verify-kubeobjects-expanded-v3":
        dataset_path = ROOT / "data" / "processed" / "kubeobjects-expanded-v3"
        result = verify_kubeobjects_dataset(dataset_path)
    elif args.command == "verify-kubeobjects-expanded-v4":
        dataset_path = ROOT / "data" / "processed" / "kubeobjects-expanded-v4"
        result = verify_kubeobjects_dataset(dataset_path)
    elif args.command == "verify-kubeobjects-expanded-v5":
        dataset_path = ROOT / "data" / "processed" / "kubeobjects-expanded-v5"
        result = verify_kubeobjects_dataset(dataset_path)
    elif args.command == "verify-kubeobjects-expanded-v6":
        dataset_path = ROOT / "data" / "processed" / "kubeobjects-expanded-v6"
        result = verify_kubeobjects_dataset(dataset_path)
    elif args.command == "build-google-clusterdata-2011-2":
        dataset_path = build_google_clusterdata_dataset(ROOT)
        result = verify_google_clusterdata_dataset(dataset_path)
    elif args.command == "verify-google-clusterdata-2011-2":
        dataset_path = (
            ROOT / "data" / "processed" / "google-clusterdata-2011-2-hosts"
        )
        result = verify_google_clusterdata_dataset(dataset_path)
    elif args.command == "build-google-clusterdata-2011-2-tasks":
        dataset_path = build_google_clusterdata_tasks_dataset(ROOT)
        result = verify_google_clusterdata_tasks_dataset(dataset_path)
    elif args.command == "build-google-clusterdata-2011-2-task-intervals":
        dataset_path = build_google_clusterdata_tasks_dataset(
            ROOT, output_dir_name=GOOGLE_TASK_INTERVAL_BUNDLE
        )
        result = verify_google_clusterdata_tasks_dataset(dataset_path)
    elif args.command == "verify-google-clusterdata-2011-2-tasks":
        dataset_path = (
            ROOT
            / "data"
            / "processed"
            / "google-clusterdata-2011-2-host-tasks"
        )
        result = verify_google_clusterdata_tasks_dataset(dataset_path)
    elif args.command == "verify-google-clusterdata-2011-2-task-intervals":
        dataset_path = ROOT / "data" / "processed" / GOOGLE_TASK_INTERVAL_BUNDLE
        result = verify_google_clusterdata_tasks_dataset(dataset_path)
    elif args.command == "stage-local-runtime-captures":
        if args.source_root is None:
            parser.error("--source-root is required for staging local captures")
        result = stage_local_runtime_captures(ROOT, args.source_root)
    elif args.command == "build-local-runtime-captures":
        dataset_path = build_local_runtime_captures_dataset(ROOT)
        result = verify_local_runtime_captures_dataset(dataset_path)
    elif args.command == "verify-local-runtime-captures":
        dataset_path = ROOT / "data" / "processed" / "local-runtime-captures"
        result = verify_local_runtime_captures_dataset(dataset_path)
    elif args.command == "build-unified-dataset":
        dataset_path = build_unified_dataset(ROOT)
        result = verify_unified_dataset(dataset_path)
    elif args.command == "build-unified-v3":
        dataset_path = build_unified_dataset(ROOT, output_dir_name="unified-v3")
        result = verify_unified_dataset(dataset_path)
    elif args.command == "build-unified-v4":
        dataset_path = build_unified_dataset(ROOT, output_dir_name="unified-v4")
        result = verify_unified_dataset(dataset_path)
    elif args.command == "build-unified-v5":
        dataset_path = build_unified_dataset(ROOT, output_dir_name="unified-v5")
        result = verify_unified_dataset(dataset_path)
    elif args.command == "build-unified-v6":
        dataset_path = build_unified_dataset(ROOT, output_dir_name="unified-v6")
        result = verify_unified_dataset(dataset_path)
    elif args.command == "build-unified-v7":
        dataset_path = build_unified_dataset(ROOT, output_dir_name="unified-v7")
        result = verify_unified_dataset(dataset_path)
    elif args.command == "build-unified-v8":
        dataset_path = build_unified_dataset(ROOT, output_dir_name="unified-v8")
        result = verify_unified_dataset(dataset_path)
    elif args.command == "verify-unified-dataset":
        dataset_path = ROOT / "data" / "processed" / "unified-v2"
        result = verify_unified_dataset(dataset_path)
    elif args.command == "verify-unified-v1":
        dataset_path = ROOT / "data" / "processed" / "unified-v1"
        result = verify_unified_dataset(dataset_path)
    elif args.command == "verify-unified-v3":
        dataset_path = ROOT / "data" / "processed" / "unified-v3"
        result = verify_unified_dataset(dataset_path)
    elif args.command == "verify-unified-v4":
        dataset_path = ROOT / "data" / "processed" / "unified-v4"
        result = verify_unified_dataset(dataset_path)
    elif args.command == "verify-unified-v5":
        dataset_path = ROOT / "data" / "processed" / "unified-v5"
        result = verify_unified_dataset(dataset_path)
    elif args.command == "verify-unified-v6":
        dataset_path = ROOT / "data" / "processed" / "unified-v6"
        result = verify_unified_dataset(dataset_path)
    elif args.command == "verify-unified-v7":
        dataset_path = ROOT / "data" / "processed" / "unified-v7"
        result = verify_unified_dataset(dataset_path)
    elif args.command == "verify-unified-v8":
        dataset_path = ROOT / "data" / "processed" / "unified-v8"
        result = verify_unified_dataset(dataset_path)
    elif args.command == "build-gnn0-tensors-v6":
        dataset_path = build_gnn0_tensors(ROOT, output_dir_name=GNN0_TENSOR_V6)
        result = verify_gnn0_tensors(dataset_path)
    elif args.command == "build-gnn0-tensors-v5":
        dataset_path = build_gnn0_tensors(ROOT, output_dir_name=GNN0_TENSOR_V5)
        result = verify_gnn0_tensors(dataset_path)
    elif args.command == "verify-gnn0-tensors-v5":
        dataset_path = ROOT / "data" / "processed" / GNN0_TENSOR_V5
        result = verify_gnn0_tensors(dataset_path)
    elif args.command == "verify-gnn0-tensors-v6":
        dataset_path = ROOT / "data" / "processed" / GNN0_TENSOR_V6
        result = verify_gnn0_tensors(dataset_path)
    elif args.command == "build-gnn0-tensors-v7":
        dataset_path = build_gnn0_tensors(ROOT, output_dir_name=GNN0_TENSOR_V7)
        result = verify_gnn0_tensors(dataset_path)
    elif args.command == "verify-gnn0-tensors-v7":
        dataset_path = ROOT / "data" / "processed" / GNN0_TENSOR_V7
        result = verify_gnn0_tensors(dataset_path)
    elif args.command == "build-gnn0-tensors-v8":
        dataset_path = build_gnn0_tensors(ROOT, output_dir_name=GNN0_TENSOR_V8)
        result = verify_gnn0_tensors(dataset_path)
    elif args.command == "verify-gnn0-tensors-v8":
        dataset_path = ROOT / "data" / "processed" / GNN0_TENSOR_V8
        result = verify_gnn0_tensors(dataset_path)
    elif args.command == "train-gnn0-development":
        from logrca.training.gnn0_mlp import train_development

        result = train_development(ROOT)
    elif args.command == "train-gnn0-development-v6":
        from logrca.training.gnn0_mlp import train_development

        result = train_development(ROOT, tensor_bundle_name=GNN0_TENSOR_V6)
    elif args.command == "train-gnn0-development-v7":
        from logrca.training.gnn0_mlp import train_development

        result = train_development(ROOT, tensor_bundle_name=GNN0_TENSOR_V7)
    elif args.command == "train-gnn0-development-v8":
        from logrca.training.gnn0_mlp import train_development

        result = train_development(ROOT, tensor_bundle_name=GNN0_TENSOR_V8)
    elif args.command == "train-gnn0-development-v5":
        from logrca.training.gnn0_mlp import train_development

        result = train_development(ROOT, tensor_bundle_name=GNN0_TENSOR_V5)
    else:
        result = verify_dataset(dataset_path)
    print(result)


if __name__ == "__main__":
    main()
