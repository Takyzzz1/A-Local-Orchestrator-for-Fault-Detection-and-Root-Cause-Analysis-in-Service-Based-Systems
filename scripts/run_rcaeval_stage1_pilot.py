"""Run the preregistered, single-development-scope GNN1/GNN2 pilot."""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from cryptography.fernet import Fernet
from sklearn.model_selection import GroupShuffleSplit
from torch_geometric.data import Batch, Data

sys.path.insert(0, str(Path(__file__).resolve().parent))

import audit_rcaeval_rf as audit
import run_rcaeval_nested_dev as pilot
import train_rcaeval_full_dev as full

BASE = Path("runs/rcaeval-v2")
ROOT = BASE / "phase1-taxonomy"
RUN = BASE / "gnn1-full-dev-paired"
CACHE = BASE / "feature-cache/fault_type-cpu-width30"
GATE = RUN / "PHASE1-GATE.json"
GATE_HASH = RUN / "PHASE1-GATE.sha256"
PARTIAL = RUN / "PHASE1-PILOT.partial.json"
OUTPUT = RUN / "PHASE1-PILOT.json"
AXIS, OUTER, INNER = "fault_type", "cpu", "delay"
WIDTH = 30
SEEDS = (1305, 1306, 1307)
FIT_CAP_SECONDS = 120


def load_tensor_templates(task: str, allowed: set[str], excluded: set[str]) -> dict:
    path = CACHE / f"{task.lower()}.npz"
    manifest = json.loads((CACHE / "MANIFEST.json").read_text(encoding="utf-8"))
    expected = manifest["caches"][task]["sha256"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Tensor cache checksum mismatch: {path}")

    templates = defaultdict(dict)
    with np.load(path, allow_pickle=False) as archive:
        cases = set(archive["case_ids"].tolist())
        if cases & excluded or not cases <= allowed:
            raise ValueError(f"Cache includes a holdout or out-of-scope case: {task}")
        node_offsets = archive["node_offsets"]
        edge_offsets = archive["edge_offsets"]
        for i, case in enumerate(archive["case_ids"].tolist()):
            nodes = slice(node_offsets[i], node_offsets[i + 1])
            edges = slice(edge_offsets[i], edge_offsets[i + 1])
            edge_pairs = archive["edge_pairs"][edges].copy()
            data = Data(
                x=torch.from_numpy(archive["x"][nodes].copy()),
                base=torch.from_numpy(archive["base"][nodes].copy()),
                edge_index=torch.from_numpy(edge_pairs.T.astype(np.int64, copy=True)).contiguous(),
                y=torch.tensor([int(archive["y"][i])], dtype=torch.long),
                group=torch.from_numpy(archive["group"][nodes].astype(np.int64, copy=True)),
                num_nodes=node_offsets[i + 1] - node_offsets[i],
            )
            target = int(archive["y"][i])
            if target in templates[case]:
                raise ValueError(f"Duplicate cache record key: {task} {case} {target}")
            templates[case][target] = data
    return templates


def assemble_cached(records: list, condition: str, seed: int, task: str, templates: dict) -> list:
    output = []
    for record in records:
        source = templates[record[0]][int(record[1])]
        pairs = source.edge_index.cpu().numpy().T
        if condition == "edge-free":
            pairs = np.empty((0, 2), dtype=np.int64)
        elif condition == "shuffled" and len(pairs):
            case_seed = seed + int(hashlib.sha256(record[0].encode()).hexdigest()[:7], 16)
            pairs = np.column_stack(
                (pairs[:, 0], np.random.default_rng(case_seed).permutation(pairs[:, 1]))
            )

        edge_index = torch.as_tensor(pairs.T, dtype=torch.long).reshape(2, -1).contiguous()
        n = source.num_nodes
        incoming = np.bincount(pairs[:, 1], minlength=n) if len(pairs) else np.zeros(n, dtype=int)
        outgoing = np.bincount(pairs[:, 0], minlength=n) if len(pairs) else np.zeros(n, dtype=int)
        group = np.where(incoming > 0, 2, np.where(outgoing > 0, 1, 0))
        output.append(
            Data(
                x=source.x,
                base=source.base,
                edge_index=edge_index,
                y=source.y,
                group=torch.as_tensor(group, dtype=torch.long),
                num_nodes=n,
            )
        )
    return output


def fit_capped(
    fit: list,
    stop: list,
    test: list,
    task: str,
    depth: int,
    seed: int,
    config: tuple,
    fit_started: float,
) -> tuple[list, int, int]:
    lr, hidden, dropout, epoch_cap = config
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = full.ResidualRanker(task, "flat", 60 // WIDTH, depth, hidden, dropout).to(full.DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.001)
    best, best_epoch, state = float("inf"), -1, None

    def check_cap() -> None:
        if time.perf_counter() - fit_started >= FIT_CAP_SECONDS:
            raise TimeoutError(f"{FIT_CAP_SECONDS}s fit limit reached")

    last_epoch = 0
    for epoch in range(epoch_cap):
        check_cap()
        model.train()
        permutation = rng.permutation(len(fit))
        for start in range(0, len(permutation), full.BATCH_SIZE):
            check_cap()
            batch = Batch.from_data_list(
                [fit[int(i)] for i in permutation[start : start + full.BATCH_SIZE]]
            )
            optimizer.zero_grad(set_to_none=True)
            loss = full.loss_for(model, batch.to(full.DEVICE), task)
            loss.backward()
            optimizer.step()

        model.eval()
        validation_loss = 0.0
        with torch.no_grad():
            for start in range(0, len(stop), full.BATCH_SIZE):
                check_cap()
                batch = Batch.from_data_list(stop[start : start + full.BATCH_SIZE]).to(full.DEVICE)
                validation_loss += float(full.loss_for(model, batch, task)) * batch.num_graphs
        validation_loss /= len(stop)
        last_epoch = epoch + 1
        if validation_loss < best - 1e-5:
            best, best_epoch = validation_loss, epoch
            state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        if epoch - best_epoch >= full.PATIENCE:
            break

    if state is None:
        raise RuntimeError("No training epoch completed")
    check_cap()
    model.load_state_dict(state)
    model.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(test), full.BATCH_SIZE):
            check_cap()
            batch = Batch.from_data_list(test[start : start + full.BATCH_SIZE]).to(full.DEVICE)
            scores = model(batch).cpu()
            if task == "GNN1":
                predictions.extend(torch.sigmoid(scores).tolist())
            else:
                predictions.extend(
                    part.numpy() for part in torch.split(scores, batch.ptr.diff().tolist())
                )
    check_cap()
    return predictions, best_epoch + 1, last_epoch


def main() -> None:
    if OUTPUT.exists() or PARTIAL.exists():
        raise FileExistsError("Refusing to overwrite an existing phase-one pilot")
    if shutil.disk_usage("C:\\").free < 3 * 1024**3:
        raise RuntimeError("C: has less than 3 GiB free; refusing to run")

    gate_bytes = GATE.read_bytes()
    registered_hash = GATE_HASH.read_text(encoding="ascii").split()[0]
    if hashlib.sha256(gate_bytes).hexdigest() != registered_hash:
        raise ValueError("Registered phase gate SHA-256 does not match")
    gate = json.loads(gate_bytes)
    if gate["scope"]["frame_seconds"] != WIDTH or gate["scope"]["seeds"] != list(SEEDS):
        raise ValueError("Pilot arguments differ from the preregistered gate")

    torch.set_num_threads(1)
    pilot.WIDTH = WIDTH
    seal = pilot.common.manifest(ROOT)
    key = pilot.common.verified(ROOT, seal, "scorer-key").read_bytes()
    cipher = Fernet(key)
    meta = audit.repeat_groups(BASE, key)
    folds = pilot.common.rows(pilot.common.verified(ROOT, seal, "FOLDS.csv"))
    membership = defaultdict(set)
    for row in folds:
        if row["partition"] == "holdout":
            membership[row["axis"], row["family"]].add(row["case"])

    excluded = membership[AXIS, OUTER]
    validation_family = membership[AXIS, INNER]
    allowed = set(meta) - excluded
    if excluded & allowed or excluded & validation_family or not validation_family <= allowed:
        raise ValueError("Invalid development-only split; no fit was started")

    records_by_task = {}
    eligible_by_task = {}
    source_seconds = {}
    for task in ("GNN1", "GNN2"):
        start = time.perf_counter()
        records = {
            case: pilot.load_case(ROOT, seal, case, allowed, cipher, task)
            for case in sorted(allowed)
        }
        source_seconds[task] = time.perf_counter() - start
        eligible = {case for case, values in records.items() if values}
        records_by_task[task] = records
        eligible_by_task[task] = eligible

    templates = {
        task: load_tensor_templates(task, allowed, excluded) for task in ("GNN1", "GNN2")
    }
    for task in ("GNN1", "GNN2"):
        for case in eligible_by_task[task]:
            if case not in templates[task] or len(templates[task][case]) != len(
                records_by_task[task][case]
            ):
                raise ValueError(f"Tensor cache coverage mismatch: {task}")

    per_seed = {}
    expected_gnn_fits = 0
    expected_rf_fits = 0
    timeout = None

    def write_progress(status: str) -> None:
        payload = {
            "status": status,
            "registered_gate_sha256": registered_hash,
            "per_fit_cap_seconds": FIT_CAP_SECONDS,
            "scope": {
                "axis": AXIS,
                "outer_dev_fold": OUTER,
                "inner_validation_family": INNER,
                "frame_seconds": WIDTH,
                "seeds": list(SEEDS),
                "outer_holdout_inputs_loaded": False,
                "feature_tensors_loaded_from_npz_into_ram": True,
            },
            "source_load_seconds": source_seconds,
            "per_seed": per_seed,
        }
        PARTIAL.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    for task in ("GNN1", "GNN2"):
        eligible = eligible_by_task[task]
        validation_cases = sorted(eligible & validation_family)
        train_cases = sorted(eligible - validation_family)
        if not validation_cases or not train_cases:
            raise RuntimeError(f"No development fit/validation cases: {task}")
        groups = {case: meta[case][0] for case in eligible}

        for seed in SEEDS:
            group_ids = sorted({groups[case] for case in train_cases})
            group_index = {group: index for index, group in enumerate(group_ids)}
            fit_indices, stop_indices = next(
                GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed).split(
                    train_cases,
                    groups=[group_index[groups[case]] for case in train_cases],
                )
            )
            fit_cases = [train_cases[int(i)] for i in fit_indices]
            stop_cases = [train_cases[int(i)] for i in stop_indices]
            fit_records = [r for case in fit_cases for r in records_by_task[task][case]]
            stop_records = [r for case in stop_cases for r in records_by_task[task][case]]
            validation_records = [
                r for case in validation_cases for r in records_by_task[task][case]
            ]
            if not fit_records or not stop_records or not validation_records:
                raise RuntimeError(f"Empty record split: {task}/{seed}")
            if (set(fit_cases) | set(stop_cases) | set(validation_cases)) & excluded:
                raise ValueError("A holdout case entered the dev fit")

            result_key = f"{task}/{seed}"
            per_seed[result_key] = {
                "fit_cases": len(fit_cases),
                "stop_cases": len(stop_cases),
                "validation_cases": len(validation_cases),
                "fits": {},
            }

            start = time.perf_counter()
            simple_rules = [
                (tuple(range(7)), "max"),
                (tuple(range(7)), "persistent"),
                *[((channel,), aggregation) for channel in range(7) for aggregation in ("max", "persistent")],
            ]
            selected_rule = max(
                simple_rules,
                key=lambda rule: audit.score(
                    fit_records, audit.rule_predictions(fit_records, task, *rule), task
                ),
            )
            simple_predictions = audit.rule_predictions(
                validation_records, task, *selected_rule
            )
            threshold = 3.0 if task == "GNN1" else 0.5
            ci, point, bootstrap = full.grouped_ci(
                validation_records, simple_predictions, task, groups, seed, threshold
            )
            per_seed[result_key]["fits"]["simple"] = {
                "trained": False,
                "seconds": round(time.perf_counter() - start, 4),
                "rule": str(selected_rule),
                "metrics": {"point": point.tolist(), "ci95": ci},
                "_bootstrap": bootstrap.tolist(),
            }

            start = time.perf_counter()
            rf_predictions = pilot.baseline(
                fit_records, validation_records, task, "RF", seed
            )
            rf_seconds = time.perf_counter() - start
            if rf_seconds > FIT_CAP_SECONDS:
                raise TimeoutError(f"RF fit exceeded {FIT_CAP_SECONDS}s: {task}/{seed}")
            ci, point, bootstrap = full.grouped_ci(
                validation_records, rf_predictions, task, groups, seed, 0.5
            )
            per_seed[result_key]["fits"]["RF"] = {
                "trained": True,
                "seconds": round(rf_seconds, 4),
                "metrics": {"point": point.tolist(), "ci95": ci},
                "_bootstrap": bootstrap.tolist(),
            }
            expected_rf_fits += 1
            write_progress("running")

            for variant, condition, depth in (
                ("graph", "graph", 2),
                ("edge-free", "edge-free", 2),
                ("shuffled", "shuffled", 2),
                ("L0", "graph", 0),
            ):
                fit_started = time.perf_counter()
                fit_data = assemble_cached(fit_records, condition, seed, task, templates[task])
                stop_data = assemble_cached(stop_records, condition, seed, task, templates[task])
                test_data = assemble_cached(
                    validation_records, condition, seed, task, templates[task]
                )
                try:
                    predictions, best_epoch, last_epoch = fit_capped(
                        fit_data,
                        stop_data,
                        test_data,
                        task,
                        depth,
                        seed,
                        full.GRID[0],
                        fit_started,
                    )
                except TimeoutError as error:
                    per_seed[result_key]["fits"][variant] = {
                        "status": "timeout",
                        "seconds": round(time.perf_counter() - fit_started, 4),
                        "error": str(error),
                    }
                    timeout = f"{task}/{seed}/{variant}"
                    write_progress("stopped_at_fit_timeout")
                    break

                ci, point, bootstrap = full.grouped_ci(
                    validation_records, predictions, task, groups, seed, 0.5
                )
                per_seed[result_key]["fits"][variant] = {
                    "status": "completed",
                    "seconds": round(time.perf_counter() - fit_started, 4),
                    "best_epoch": best_epoch,
                    "last_epoch": last_epoch,
                    "metrics": {"point": point.tolist(), "ci95": ci},
                    "_bootstrap": bootstrap.tolist(),
                }
                expected_gnn_fits += 1
                write_progress("running")
            if timeout:
                break
        if timeout:
            break

    comparisons = {}
    gate_checks = {}
    for task in ("GNN1", "GNN2"):
        comparisons[task] = {}
        task_pass = True
        for comparator in ("RF", "simple", "edge-free", "shuffled", "L0"):
            deltas = []
            seed_deltas = []
            complete = True
            for seed in SEEDS:
                fits = per_seed.get(f"{task}/{seed}", {}).get("fits", {})
                candidate = fits.get("graph", {})
                baseline = fits.get(comparator, {})
                if (
                    candidate.get("status") != "completed"
                    or "_bootstrap" not in candidate
                    or "_bootstrap" not in baseline
                ):
                    complete = False
                    break
                graph_bootstrap = np.asarray(candidate["_bootstrap"])
                baseline_bootstrap = np.asarray(baseline["_bootstrap"])
                deltas.append(graph_bootstrap[:, 0] - baseline_bootstrap[:, 0])
                seed_deltas.append(
                    float(candidate["metrics"]["point"][0])
                    - float(baseline["metrics"]["point"][0])
                )
            if complete:
                pooled = np.mean(np.stack(deltas), axis=0)
                lower, upper = np.quantile(pooled, [0.025, 0.975])
                mean_delta = float(np.mean(seed_deltas))
                comparisons[task][comparator] = {
                    "mean_delta_primary": mean_delta,
                    "paired_ci95": [float(lower), float(upper)],
                    "per_seed_delta": seed_deltas,
                }
                if comparator in ("RF", "simple", "edge-free", "shuffled"):
                    task_pass &= mean_delta > 0 and lower > 0 and all(
                        delta > 0 for delta in seed_deltas
                    )
            else:
                comparisons[task][comparator] = {"status": "incomplete"}
                task_pass = False
        if task == "GNN1":
            task_pass &= all(
                per_seed.get(f"GNN1/{seed}", {}).get("fits", {}).get("graph", {})
                .get("metrics", {})
                .get("point", [float("inf"), float("inf")])[1]
                <= 0.05
                for seed in SEEDS
            )
        gate_checks[task] = bool(task_pass)

    report = {
        "status": "stopped_at_fit_timeout" if timeout else "completed",
        "registered_gate_sha256": registered_hash,
        "scope": {
            "development_only": True,
            "outer_holdout_inputs_loaded": False,
            "axis": AXIS,
            "outer_dev_fold": OUTER,
            "inner_validation_family": INNER,
            "frame_seconds": WIDTH,
            "seeds": list(SEEDS),
            "L2_interpretation": "GATv2 message-passing depth 2",
            "mode": "flat",
            "grid": list(full.GRID[0]),
            "tensor_cache_loaded_into_ram": True,
        },
        "fit_cap_seconds": FIT_CAP_SECONDS,
        "source_load_seconds": source_seconds,
        "counts": {
            "completed_neural_fits": expected_gnn_fits,
            "expected_neural_fits": 24,
            "completed_RF_fits": expected_rf_fits,
            "simple_rule_evaluations": len(per_seed),
        },
        "per_seed": per_seed,
        "paired_comparisons": comparisons,
        "registered_gate_checks": gate_checks,
        "phase2_authorized": False,
        "user_note": (
            "This single-scope pilot is for runtime and early signal only; it is not "
            "representative of the 14 folds and is not a conclusion. Expansion requires "
            "a separate user-approved time estimate."
        ),
    }
    for seed_result in per_seed.values():
        for fit_result in seed_result["fits"].values():
            fit_result.pop("_bootstrap", None)
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if PARTIAL.exists():
        PARTIAL.unlink()
    print(
        json.dumps(
            {
                "status": report["status"],
                "output": str(OUTPUT),
                "registered_gate_sha256": registered_hash,
                "counts": report["counts"],
                "gate_checks": gate_checks,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
