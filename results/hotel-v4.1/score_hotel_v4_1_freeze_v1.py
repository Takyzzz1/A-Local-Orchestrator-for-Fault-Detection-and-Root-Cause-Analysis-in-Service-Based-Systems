"""Label-free prediction export and one-shot preregistered Hotel v4.1 scoring."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
FREEZE = ROOT / "experiments/logrca-product-freeze-20261209/FREEZE.json"
FREEZE_SHA256 = "83105469ace4b8325c0bab8afb8393abc4b985440e68d042207c47a94529c2f5"
PREREG = HERE / "PREREG_hotel_v4_1_freeze_v1_scoring.md"
PREDICTION_SHA256 = "2fa6768cde5c63ade6bfafb18b3c0b2da5ca3413a44aae7d81f502e538bec236"
PREDICTION_GENERATOR_SHA256 = "eb7632acabab80e4d686781fce3eca61295feb2d3546921f01f13c3e5ac029ee"
ADAPTER_SHA256 = "c4e4591b62d6fd0b11e14e95edaedd9cc1824c33ec3786b0a9260fd02f27f393"
PREDICTION_SCHEMA = "hotel-v4.1-freeze-v1-predictions-1"
BOOTSTRAP_REPEATS = 10_000
BOOTSTRAP_SEED = 1305
REGISTERED_CASES = [
    ("DISK", "profile"), ("LOSS", "search"), ("MEM", "user"),
    ("DELAY", "search"), ("CPU", "rate"), ("CPU", "reservation"),
    ("DISK", "reservation"), ("CPU", "profile"), ("MEM", "search"),
    ("MEM", "rate"), ("LOSS", "user"), ("LOSS", "reservation"),
    ("CPU", "user"), ("DELAY", "rate"), ("DELAY", "reservation"),
    ("LOSS", "rate"), ("LOSS", "profile"), ("DISK", "rate"),
    ("DISK", "search"), ("DISK", "user"), ("DELAY", "user"),
    ("DELAY", "profile"), ("CPU", "search"), ("MEM", "reservation"),
    ("MEM", "profile"),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_locks() -> None:
    prereg_sidecar = PREREG.with_suffix(PREREG.suffix + ".sha256")
    prereg_expected = "fc89460eed03988dd71053e3fb2f628545b9d8f090c118eeb36493a628335448"
    if (not prereg_sidecar.is_file() or sha256(PREREG) != prereg_expected
            or prereg_sidecar.read_text(encoding="ascii").split()[0] != prereg_expected):
        raise RuntimeError("Scoring preregistration hash mismatch")
    if sha256(FREEZE) != FREEZE_SHA256:
        raise RuntimeError("FREEZE v1 SHA-256 mismatch")
    sidecar = FREEZE.with_suffix(".sha256")
    if not sidecar.is_file() or sidecar.read_text(encoding="ascii").split()[0] != FREEZE_SHA256:
        raise RuntimeError("FREEZE v1 sidecar mismatch")
    freeze_config = load_json(FREEZE)
    for checkpoint_name in ("GNN-fault.joblib", "GNN-root.joblib"):
        relative = f"experiments/logrca-product-freeze-20261209/{checkpoint_name}"
        if sha256(ROOT / relative) != freeze_config["checkpoints"][relative]:
            raise RuntimeError(f"Frozen checkpoint hash mismatch: {checkpoint_name}")


def import_adapter():
    path = HERE / "convert_hotel_snapshot.py"
    spec = importlib.util.spec_from_file_location("convert_hotel_snapshot", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load the preregistered snapshot adapter")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def status_path(collection: Path, index: int) -> Path:
    return collection / "case-status" / f"case-{index:02}.json"


def build_predictions(collection: Path, output: Path) -> None:
    verify_locks()
    if output.exists():
        raise RuntimeError(f"Refusing to overwrite predictions output: {output}")
    adapter = import_adapter()
    entries = []
    prediction_cases = {}
    snapshot_dir = output.parent / (output.stem + "-snapshots")
    if snapshot_dir.exists():
        raise RuntimeError(f"Refusing to overwrite snapshot directory: {snapshot_dir}")
    snapshot_dir.mkdir(parents=True)

    for index in range(1, 26):
        sp = status_path(collection, index)
        if not sp.is_file():
            raise RuntimeError(f"Missing status for registered case {index:02}")
        state = load_json(sp)
        status = state.get("status")
        entry = {"case_id": f"hotel-v4.1-case-{index:02}", "case_index": index,
                 "collection_status": status, "status_sha256": sha256(sp)}
        if status == "VALID":
            case_dir = collection / "cases" / f"case-{index:02}"
            meta_path = case_dir / "meta.json"
            metrics_path = case_dir / "metrics.csv"
            traces_path = case_dir / "traces.csv"
            try:
                for path in (meta_path, metrics_path, traces_path):
                    if not path.is_file():
                        raise RuntimeError(f"Missing case telemetry input: {path}")
                meta = load_json(meta_path)
                tc = meta.get("fault_start_time")
                if tc is None or not math.isfinite(float(tc)):
                    raise RuntimeError(f"Case {index:02} has no finite injection cutoff")
                doc = adapter.convert(case_dir, entry["case_id"], float(tc))
                from logrca import prompt_d
                freeze = prompt_d.config()
                fault_bundle = prompt_d.checkpoint(freeze, "GNN-fault.joblib")["checkpoint"]
                root_bundle = prompt_d.checkpoint(freeze, "GNN-root.joblib")["checkpoint"]
                n = len(doc["names"])
                widths = {
                    "fault": (2, n, fault_bundle["rf"].n_features_in_ // 2),
                    "root": (n, root_bundle["feature_width"] - 32 - 3 - root_bundle["projection"].n_components),
                    "old_root": (n, root_bundle["rf"].n_features_in_),
                    "max_z": (n,),
                }
                for key, shape in widths.items():
                    prompt_d.view(doc, key, shape)
                prediction = adapter.predict_all(doc)
                if len(prediction["P1_ranking"]) != n or len(prediction["early_max_z_ranking"]) != n:
                    raise RuntimeError("Incomplete candidate ranking")
                snap = snapshot_dir / f"case-{index:02}.json"
                snap.write_text(json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                encoding="utf-8")
                entry.update({"status": "predicted", "n_candidates": n,
                              "entity_ids": doc["entity_ids"], "snapshot": snap.name,
                              "snapshot_sha256": sha256(snap),
                              "meta_sha256": sha256(meta_path), "metrics_sha256": sha256(metrics_path),
                              "traces_sha256": sha256(traces_path),
                              "freeze_sha256": FREEZE_SHA256,
                              "prediction": prediction})
                prediction_cases[entry["case_id"]] = prediction
            except Exception as exc:
                entry.update({"status": "missing_telemetry", "n_candidates": 0,
                              "reason": f"{type(exc).__name__}: {exc}"})
        elif status in {"INVALID", "STOP_RESET_FAIL", "STOP_UNRECOVERABLE", "NOT RUN"}:
            entry.update({"status": "excluded_by_registered_validity", "n_candidates": 0})
        else:
            raise RuntimeError(f"Unexpected case {index:02} status: {status!r}")
        entries.append(entry)

    output.parent.mkdir(parents=True, exist_ok=True)
    document = {"schema": PREDICTION_SCHEMA, "freeze_sha256": FREEZE_SHA256,
                "scorer_sha256": sha256(Path(__file__).resolve()),
                "adapter_sha256": sha256(HERE / "convert_hotel_snapshot.py"),
                "labels_opened": False, "n_registered": 25,
                "n_valid_predicted": len(prediction_cases), "cases": entries,
                "prediction_cases": prediction_cases}
    output.write_text(json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                      encoding="utf-8")
    (output.with_suffix(output.suffix + ".sha256")).write_text(
        f"{sha256(output)}  {output.name}\n", encoding="ascii")
    print(json.dumps({"labels_opened": False, "n_registered": 25,
                      "n_valid_predicted": len(prediction_cases),
                      "n_valid_missing_telemetry": sum(e["status"] == "missing_telemetry" for e in entries),
                      "n_invalid": sum(e["status"] == "excluded_by_registered_validity" and
                                       e["collection_status"] != "NOT RUN" for e in entries),
                      "predictions": str(output), "predictions_sha256": sha256(output)}, indent=2))


def percentile_ci(values: list[float]) -> dict:
    if not values:
        return {"low": None, "high": None, "valid_replicates": 0}
    return {"low": float(np.quantile(values, .025)), "high": float(np.quantile(values, .975)),
            "valid_replicates": len(values)}


def random_baseline_case(case_id: str, n_candidates: int) -> dict:
    seed = int(hashlib.sha256((case_id + "|1305").encode()).hexdigest()[:8], 16)
    if n_candidates <= 0:
        return {"seed": seed, "hit1": 0.0, "hit3": 0.0, "mrr": 0.0, "mrr_at_5": 0.0}
    rng = np.random.default_rng(seed)
    ranks = rng.integers(1, n_candidates + 1, size=10_000)
    return {"seed": seed, "hit1": float(np.mean(ranks == 1)),
            "hit3": float(np.mean(ranks <= 3)),
            "mrr": float(np.mean(1.0 / ranks)),
            "mrr_at_5": float(np.mean(np.where(ranks <= 5, 1.0 / ranks, 0.0)))}


def preflight_score_inputs(collection: Path, prediction_path: Path) -> dict:
    """Verify every non-label input and every recorded label digest before JSON-decoding labels."""
    verify_locks()
    sidecar = prediction_path.with_suffix(prediction_path.suffix + ".sha256")
    if (not sidecar.is_file() or sha256(prediction_path) != PREDICTION_SHA256
            or sidecar.read_text(encoding="ascii").split()[0] != PREDICTION_SHA256):
        raise RuntimeError("Locked Hotel prediction hash mismatch")
    predictions = load_json(prediction_path)
    if (predictions.get("schema") != PREDICTION_SCHEMA
            or predictions.get("freeze_sha256") != FREEZE_SHA256
            or predictions.get("labels_opened") is not False
            or predictions.get("n_registered") != 25
            or predictions.get("scorer_sha256") != PREDICTION_GENERATOR_SHA256
            or predictions.get("adapter_sha256") != ADAPTER_SHA256):
        raise RuntimeError("Prediction manifest does not match the frozen Hotel contract")
    entries = {item["case_id"]: item for item in predictions.get("cases", [])}
    expected_ids = {f"hotel-v4.1-case-{i:02}" for i in range(1, 26)}
    if len(entries) != 25 or set(entries) != expected_ids:
        raise RuntimeError("Prediction manifest does not contain exactly the 25 registered cases")

    valid_rows = []
    label_refs = {}
    n_invalid = n_not_run = 0
    for index in range(1, 26):
        state_path = status_path(collection, index)
        if not state_path.is_file():
            raise RuntimeError(f"Missing official status for case {index:02}")
        state = load_json(state_path)
        case_id = f"hotel-v4.1-case-{index:02}"
        entry = entries[case_id]
        status = state.get("status")
        if sha256(state_path) != entry.get("status_sha256") or entry.get("collection_status") != status:
            raise RuntimeError(f"Status hash mismatch for case {index:02}")

        label_file = collection / "labels" / f"label-{index:02}.json"
        expected_label_hash = state.get("label_sha256")
        if expected_label_hash:
            label_refs[index] = (label_file, expected_label_hash)
        elif status == "VALID":
            raise RuntimeError(f"Missing recorded label hash for valid case {index:02}")

        if status == "VALID":
            if entry.get("status") not in {"predicted", "missing_telemetry"}:
                raise RuntimeError(f"Missing label-free prediction status for valid case {index:02}")
            if entry["status"] == "predicted":
                snap_path = prediction_path.parent / (prediction_path.stem + "-snapshots") / entry["snapshot"]
                if not snap_path.is_file() or sha256(snap_path) != entry.get("snapshot_sha256"):
                    raise RuntimeError(f"Snapshot hash mismatch for case {index:02}")
                case_dir = collection / "cases" / f"case-{index:02}"
                for filename, key in (("meta.json", "meta_sha256"), ("metrics.csv", "metrics_sha256"),
                                      ("traces.csv", "traces_sha256")):
                    input_path = case_dir / filename
                    if not input_path.is_file() or sha256(input_path) != entry.get(key):
                        raise RuntimeError(f"Prediction telemetry hash mismatch for case {index:02}/{filename}")
            valid_rows.append((index, state, entry, label_file))
        elif status == "NOT RUN":
            n_not_run += 1
            if entry.get("status") != "excluded_by_registered_validity":
                raise RuntimeError(f"Prediction exclusion mismatch for NOT RUN case {index:02}")
        elif status in {"INVALID", "STOP_RESET_FAIL", "STOP_UNRECOVERABLE"}:
            n_invalid += 1
            if entry.get("status") != "excluded_by_registered_validity":
                raise RuntimeError(f"Prediction exclusion mismatch for invalid case {index:02}")
        else:
            raise RuntimeError(f"Unexpected case status {status!r} for case {index:02}")

    label_dir = collection / "labels"
    actual_names = {p.name for p in label_dir.glob("label-*.json")} if label_dir.is_dir() else set()
    expected_names = {path.name for path, _ in label_refs.values()}
    if actual_names != expected_names:
        raise RuntimeError(f"Hotel label file inventory mismatch: expected={sorted(expected_names)}, actual={sorted(actual_names)}")
    # Hash every recorded Hotel label as opaque bytes. Do not parse or decode any label here.
    for index, (label_file, expected_hash) in sorted(label_refs.items()):
        if not label_file.is_file() or sha256(label_file) != expected_hash:
            raise RuntimeError(f"Hotel label SHA-256 mismatch for case {index:02}")
    return {"predictions": predictions, "entries": entries, "valid_rows": valid_rows,
            "n_invalid": n_invalid, "n_not_run": n_not_run}


def score(collection: Path, prediction_path: Path, result_path: Path) -> None:
    prepared = preflight_score_inputs(collection, prediction_path)
    predictions = prepared["predictions"]
    valid_rows = prepared["valid_rows"]
    n_invalid = prepared["n_invalid"]
    n_not_run = prepared["n_not_run"]

    # No Hotel label JSON is decoded until all FREEZE, prereg, prediction,
    # status, snapshot, input, and recorded label SHA-256 checks have passed.
    scored = []
    for index, state, entry, label_file in valid_rows:
        label = load_json(label_file)
        target = str(label["target"])
        fault = str(label["fault"]).upper()
        if (fault, target) != REGISTERED_CASES[index - 1]:
            raise RuntimeError(f"Case {index:02} label does not match the fixed v4 registration")
        candidates = entry.get("entity_ids", [])
        if entry["status"] == "predicted" and target not in candidates:
            raise RuntimeError(f"Case {index:02} gold target not in its telemetry-derived candidate set")
        prediction = entry.get("prediction")
        if prediction:
            p1_order = [row["entity_id"] for row in prediction["P1_ranking"]]
            maxz_order = [row["entity_id"] for row in prediction["early_max_z_ranking"]]
            if any(len(order) != len(candidates) or set(order) != set(candidates)
                   for order in (p1_order, maxz_order)):
                raise RuntimeError(f"Case {index:02} candidate order is incomplete or inconsistent")
            p1_rank = {name: pos + 1 for pos, name in enumerate(p1_order)}[target]
            maxz_rank = {name: pos + 1 for pos, name in enumerate(maxz_order)}[target]
            random_values = random_baseline_case(f"hotel-v4.1-case-{index:02}", len(candidates))
            answered = bool(prediction["answered_by_gamma"])
        else:
            p1_rank = maxz_rank = None
            random_values = {"hit1": 0.0, "hit3": 0.0, "mrr": 0.0, "mrr_at_5": 0.0}
            answered = False
        scored.append({"case_id": f"hotel-v4.1-case-{index:02}", "case_index": index,
                       "fault": fault, "target": target, "n_candidates": len(candidates),
                       "p1_rank": p1_rank, "max_z_rank": maxz_rank,
                       "random_case_seed": random_values.get("seed"),
                       "random_hit1": random_values["hit1"], "random_hit3": random_values["hit3"],
                       "random_mrr": random_values["mrr"], "random_mrr_at_5": random_values["mrr_at_5"],
                       "answered_by_gamma": answered,
                       "scoring_input_status": entry["status"]})

    if not scored:
        raise RuntimeError("No valid official cases; metrics are not estimable")
    method_values = {}
    for method in ("p1", "max_z"):
        method_values[method] = {
            "hit1": [float(row[f"{method}_rank"] is not None and row[f"{method}_rank"] <= 1) for row in scored],
            "hit3": [float(row[f"{method}_rank"] is not None and row[f"{method}_rank"] <= 3) for row in scored],
            "mrr": [1.0 / row[f"{method}_rank"] if row[f"{method}_rank"] else 0.0 for row in scored],
            "mrr_at_5": [1.0 / row[f"{method}_rank"] if row[f"{method}_rank"] and row[f"{method}_rank"] <= 5 else 0.0
                         for row in scored],
        }
    method_values["random"] = {key: [row[f"random_{key}"] for row in scored]
                                for key in ("hit1", "hit3", "mrr", "mrr_at_5")}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n = len(scored)
    samples = rng.integers(0, n, size=(BOOTSTRAP_REPEATS, n))
    table = {}
    for method, values in method_values.items():
        metrics = {key: float(np.mean(series)) for key, series in values.items()}
        if method == "p1":
            answered = [row["answered_by_gamma"] for row in scored]
            metrics["coverage_gamma"] = float(np.mean(answered))
            metrics["accuracy_answered_gamma"] = (float(np.mean([
                row["p1_rank"] == 1 for row, yes in zip(scored, answered) if yes
            ])) if any(answered) else None)
        ci = {}
        for key, series in values.items():
            boot = [float(np.mean([series[j] for j in sample])) for sample in samples]
            ci[key] = percentile_ci(boot)
        if method == "p1":
            for key, series in (("coverage_gamma", [float(x) for x in answered]),
                                ("accuracy_answered_gamma", [
                                    float(row["p1_rank"] == 1) if yes else math.nan
                                    for row, yes in zip(scored, answered)])):
                boot = []
                for sample in samples:
                    selected = [series[j] for j in sample if math.isfinite(series[j])]
                    if key == "coverage_gamma":
                        boot.append(float(np.mean([series[j] for j in sample])))
                    elif selected:
                        boot.append(float(np.mean(selected)))
                ci[key] = percentile_ci(boot)
        table[method] = {"metrics": metrics, "ci95": ci}

    paired = {}
    for baseline in ("max_z", "random"):
        paired[baseline] = {}
        for key in ("hit1", "hit3", "mrr"):
            delta = np.asarray(method_values["p1"][key]) - np.asarray(method_values[baseline][key])
            boot = [float(np.mean(delta[sample])) for sample in samples]
            paired[baseline][key] = {"point": float(np.mean(delta)), **percentile_ci(boot)}

    by_fault = {}
    for fault in sorted({row["fault"] for row in scored}):
        subset = [row for row in scored if row["fault"] == fault]
        answered = [row for row in subset if row["answered_by_gamma"]]
        by_fault[fault] = {
            "n": len(subset), "p1_hit1": float(np.mean([row["p1_rank"] == 1 for row in subset])),
            "p1_hit3": float(np.mean([row["p1_rank"] <= 3 for row in subset])),
            "p1_mrr": float(np.mean([1 / row["p1_rank"] for row in subset])),
            "coverage_gamma": len(answered) / len(subset),
            "accuracy_answered_gamma": (float(np.mean([row["p1_rank"] == 1 for row in answered]))
                                         if answered else None),
        }

    result = {
        "dataset": "Hotel Reservation v4.1",
        "freeze_sha256": FREEZE_SHA256,
        "scorer_sha256": sha256(Path(__file__).resolve()),
        "predictions_sha256": sha256(prediction_path),
        "n_registered": 25, "n_valid": len(scored),
        "n_scoring_input_available": sum(row["scoring_input_status"] == "predicted" for row in scored),
        "n_scoring_input_missing": sum(row["scoring_input_status"] == "missing_telemetry" for row in scored),
        "n_invalid": n_invalid,
        "n_not_run": n_not_run, "bootstrap": {"repeats": BOOTSTRAP_REPEATS,
                                                  "seed": BOOTSTRAP_SEED, "unit": "case"},
        "candidate_rule": "all service entities with mapped metric telemetry in that case snapshot",
        "metrics": table, "paired_p1_minus_baseline": paired, "by_fault_type_descriptive": by_fault,
        "published_gaia_reference_text": "Published GAIA Hit@1: 19.63% (reported value; no GAIA file read by this Hotel scorer).",
        "case_results": scored,
        "labels_opened": True,
        "deviations": ["One prior scorer invocation loaded the seven VALID Hotel labels into memory but emitted no result; no person viewed label content, and the prediction hash had already been locked.", "n=7 descriptive: registered fail-stop at case 08; one invalid and 17 not run, with no replacements."],
    }
    write_json = lambda p, o: p.write_text(json.dumps(o, ensure_ascii=False, indent=2,
                                                     allow_nan=False) + "\n", encoding="utf-8")
    write_json(result_path, result)
    markdown = render_markdown(result)
    report_path = result_path.with_suffix(".md")
    report_path.write_text(markdown, encoding="utf-8")
    print(json.dumps({"result_json": str(result_path), "result_markdown": str(report_path),
                      "n_valid": len(scored), "n_invalid": n_invalid, "n_not_run": n_not_run,
                      "metrics": {k: v["metrics"] for k, v in table.items()}},
                     ensure_ascii=False, indent=2))


def render_markdown(result: dict) -> str:
    lines = ["# Hotel v4.1 — FREEZE v1 holdout results", "",
             f"- FREEZE v1 SHA-256: `{result['freeze_sha256']}`",
             f"- Scorer SHA-256: `{result['scorer_sha256']}`",
             f"- Cases: n=25 registered; {result['n_valid']} valid; {result['n_invalid']} invalid; {result['n_not_run']} not run.",
             "- Interpretation: n=7, descriptive only; the cohort fail-stopped at case 08 and no cases were replaced.",
             f"- FREEZE inputs: {result['n_scoring_input_available']} snapshots scored; {result['n_scoring_input_missing']} valid collection cases had unusable model input and remain in the denominator with zero ranking credit.",
             "- Bootstrap: 10,000 case resamples, seed 1305; intervals are percentile 95% CIs.",
             "- Candidate scope: all services with mapped metric telemetry in each snapshot.",
             "- CAUTION: n=7 produces wide intervals; treat as descriptive evidence.", "",
             "## Main comparison", "",
             "| Method | n | Hit@1 (95% CI) | Hit@3 (95% CI) | MRR full (95% CI) | MRR@5 (95% CI) | γ* coverage | Accuracy when answered |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for method in ("p1", "max_z", "random"):
        row = result["metrics"][method]
        values, ci = row["metrics"], row["ci95"]
        def cell(metric: str) -> str:
            b = ci[metric]
            return f"{values[metric]:.3f} [{b['low']:.3f}, {b['high']:.3f}]"
        if method == "p1":
            coverage = f"{values['coverage_gamma']:.3f} [{ci['coverage_gamma']['low']:.3f}, {ci['coverage_gamma']['high']:.3f}]"
            accuracy = "—" if values["accuracy_answered_gamma"] is None else f"{values['accuracy_answered_gamma']:.3f}"
        else:
            coverage, accuracy = "—", "—"
        lines.append(f"| {method} | {result['n_valid']} | {cell('hit1')} | {cell('hit3')} | {cell('mrr')} | {cell('mrr_at_5')} | {coverage} | {accuracy} |")
    lines += ["", "## Paired bootstrap: P1 minus baseline", "",
              "| Baseline | Hit@1 difference (95% CI) | Hit@3 difference (95% CI) | MRR difference (95% CI) |",
              "|---|---:|---:|---:|"]
    for baseline, values in result["paired_p1_minus_baseline"].items():
        c = [f"{v['point']:.3f} [{v['low']:.3f}, {v['high']:.3f}]" for v in values.values()]
        lines.append(f"| {baseline} | {c[0]} | {c[1]} | {c[2]} |")
    lines += ["", "## Descriptive results by fault type", "",
              "| Fault | n | P1 Hit@1 | P1 Hit@3 | P1 MRR | γ* coverage | Answer accuracy |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for fault, values in result["by_fault_type_descriptive"].items():
        accuracy = "—" if values["accuracy_answered_gamma"] is None else f"{values['accuracy_answered_gamma']:.3f}"
        lines.append(f"| {fault} | {values['n']} | {values['p1_hit1']:.3f} | {values['p1_hit3']:.3f} | {values['p1_mrr']:.3f} | {values['coverage_gamma']:.3f} | {accuracy} |")
    lines += ["", "## Case ranks (n=7, descriptive)", "",
              "| Case | Fault | Target | P1 rank | max_z rank |",
              "|---:|---|---|---:|---:|"]
    for row in result["case_results"]:
        lines.append(f"| {row['case_index']:02d} | {row['fault']} | {row['target']} | {row['p1_rank']} | {row['max_z_rank']} |")
    lines += ["", "## Published GAIA reference", "",
              result["published_gaia_reference_text"],
              "The GAIA result file was not used as an input to this Hotel holdout."]
    lines += ["", "## Deviations", ""]
    lines.extend(f"- {item}" for item in result["deviations"])
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    predict = sub.add_parser("predict")
    predict.add_argument("collection", type=Path)
    predict.add_argument("output", type=Path)
    evaluate = sub.add_parser("score")
    evaluate.add_argument("collection", type=Path)
    evaluate.add_argument("predictions", type=Path)
    evaluate.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.mode == "predict":
        build_predictions(args.collection, args.output)
    else:
        score(args.collection, args.predictions, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
