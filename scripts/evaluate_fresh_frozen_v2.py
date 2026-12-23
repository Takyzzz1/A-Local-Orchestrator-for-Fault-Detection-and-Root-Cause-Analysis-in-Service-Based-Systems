"""Evaluate locked v2 checkpoints on new bundles; never open inherited Test-carved."""
import hashlib
import json
from collections import defaultdict
from datetime import datetime

import numpy as np
import torch
from scipy.special import expit, softmax
from scipy.stats import binomtest

from evaluate_split_v2_test_once import load_models, preflight
from run_dec04_gnn0_resolver import exact_kinds, row_locator
from run_dec04_gnn2_nested import candidate_features, rank_scores
from split_v2_sprint_common import DATASET, ROOT, RUNS, TZ, counts, finish, key, load_split, read, sha, status, write
from train_gnn0_dkg_structural_adapter import pointer_get
from train_split_v2_fusion import fault_metrics, predict, root_input, root_metrics
from train_split_v2_gnn0 import enrich, metrics as type_metrics, mlp_model, predict_mlp, vectorize
from train_split_v2_gnn1 import MODES, PRE_FEATURES, CONTEXT_GROUPS, infer_neural, materialize, rf_features, rf_scores, score_report
from train_split_v2_gnn2 import aggregate, build_candidates, case_proposals, enrich_case, evaluate
from train_gnn2_dkg_26_proxy import TELEMETRY

COLLECTION = RUNS / "data-expansion-v3-eval-v1"
OUT = RUNS / "fresh-test-frozen-v2-v1"


def dataset(split, frozen):
    if split == "test-fresh" and not (OUT / "OPENED.json").is_file():
        raise PermissionError("No Test-fresh lease")
    if split not in ("test-fresh", "validation-new"):
        raise ValueError(split)
    blob = (COLLECTION / f"{split}.jsonl").read_bytes()
    if hashlib.sha256(blob).hexdigest() != frozen["files"][split]:
        raise ValueError("Frozen split checksum mismatch")
    pairs = [json.loads(line) for line in blob.splitlines()]
    return [(r["history"], r["proposal"]) for r in pairs]


def bundle_report(frozen):
    source = read(DATASET / "report.json")
    source["source_manifests_sha256"] = {
        m["name"]: m["source_manifest_sha256"] for m in frozen["bundles"]
    }
    return source


def structures(rows, source):
    traces, manifests, result = {}, {}, []
    for row in rows:
        name, file = row["source_bundle"], row["source_file"]
        folder = ROOT / "results" / name
        if folder.resolve().parent != (ROOT / "results").resolve():
            raise ValueError("Source escapes results")
        if name not in manifests:
            path = folder / "manifest.json"
            if sha(path) != source["source_manifests_sha256"][name]:
                raise ValueError("Bundle manifest changed")
            manifests[name] = read(path)
        path = folder / file
        if path not in traces:
            digest = row["source_sha256"]
            if manifests[name]["files"][file] != digest or sha(path) != digest:
                raise ValueError("Source trace changed")
            traces[path] = read(path)
        trace = traces[path]
        windows = []
        uid = row["target_entity_id"]
        for w in row["windows"]:
            frame = pointer_get(trace, w["source_pointer"])
            if not isinstance(frame, dict):
                frame = {}
            if "available_at" in frame and frame["available_at"] >= w["cutoff"]:
                raise ValueError("Late source frame")
            nodes = {o["uid"]: o for o in frame.get("objects", [])
                     if isinstance(o, dict) and isinstance(o.get("uid"), str)}
            nodes.setdefault(uid, {})
            # The frozen v2 MLP consumes target spec shape and own telemetry only.
            windows.append((nodes, [], uid))
        result.append(windows)
    return result


def type_score(records, checkpoint, source):
    raw = [r for r, _ in records]
    rows = enrich(raw, structures(raw, source))
    classes = checkpoint["classes"]
    x = vectorize(rows, checkpoint["vocab"])
    models = []
    for state in checkpoint["weights"]:
        model = mlp_model(x.shape[1], len(classes))
        model.load_state_dict(state)
        models.append(model.eval())
    logits = predict_mlp(models, x)
    p = softmax(logits / checkpoint["temperature"], axis=1)
    kind = exact_kinds(rows, DATASET, source)
    api = [row_locator(r) for r in rows]
    k, a = (np.array([classes.index(v) if v in classes else -1 for v in values]) for values in (kind, api))
    conflict = (k >= 0) & (a >= 0) & (k != a)
    union = np.where(conflict, -1, np.where(k >= 0, k, a))
    return logits, p, k, a, union, conflict


def anomaly_inputs(records, source):
    data = materialize(records, source, **TELEMETRY)
    offset = defaultdict(int)
    histories, truth = [], []
    for row, approval in records:
        side = row["split"]
        h, y, group = data[side][offset[side]]
        offset[side] += 1
        if group != row["group_id"] or int(y) != int(approval["proposed_label"] == "fault"):
            raise ValueError("History alignment differs from source")
        histories.append(h)
        truth.append(int(y))
    width = len(source["model_feature_columns"])
    starts = (width + len(PRE_FEATURES) + np.cumsum([0] + [len(c) for c in CONTEXT_GROUPS.values()]))[:-1]
    context = np.array([any(bool((f.node_features[f.target_rows[0], starts] < .5).any()) for f in h)
                        for h in histories])
    return histories, np.asarray(truth), context, width


def evaluate_new(records, models, source):
    a, b, rf, c, p3, base, seq = models
    if not records:
        return {"status": "NOT ESTIMABLE", "counts": counts([])}
    out = {"counts": counts(records), "gnn1": {}, "p3": {}}
    h, y, context, width = anomaly_inputs(records, source)
    z0, p0, k, api, u, conflict = type_score(records, a, source)
    truth = np.array([a["classes"].index(r["target_entity_class"]) for r, _ in records])
    out["gnn0"] = type_metrics(records, truth, p0, a["classes"], k, api, u, conflict, a["confidence"])
    resolved = u >= 0
    if resolved.any():
        lower, upper = binomtest(int((u[resolved] == truth[resolved]).sum()),
                                 int(resolved.sum())).proportion_ci(method="exact")
        out["gnn0"]["resolver_cp95_rows"] = [lower, upper]
    extra = {}
    for name, state in b.items():
        z, p = infer_neural(records, h, width, state, name)
        extra[name] = z
        out["gnn1"][name] = score_report(records, y, context, p, state["thresholds"])
    z = rf_scores(rf["models"], rf_features([r for r, _ in records]))
    out["gnn1"]["nonsemantic_rf"] = score_report(records, y, context, expit(z / rf["temperature"]), rf["thresholds"])
    descriptor = build_candidates(records, a["classes"], width)
    cases = []
    if descriptor:
        proposals, offsets = case_proposals(records, descriptor)
        raw, p, _, _, verified, _ = type_score(proposals, a, source)
        assigned = np.where(verified >= 0, verified, np.where(p.max(1) >= a["confidence"], p.argmax(1), -1))
        state = b["telemetry_only"]
        for i, d in descriptor.items():
            row = records[i][0]
            sel = offsets[i]
            item = candidate_features(d, row, state["outer"], state["config"], state["temperature"], width)
            cases.append(enrich_case(item, row, {"logits": raw[sel], "resolver_or_model": assigned[sel],
                                                 "resolver": verified[sel]}))
    ranked, _ = evaluate(cases, base, seq, c["prior"], c["classes"])
    out["gnn2"] = aggregate(ranked, set(c["train_keys"]), set(c["legacy_keys"]))
    keys = np.asarray([key(r["group_id"]) for r, _ in records])
    roots = np.asarray([case["key"] for case in cases])
    for mode, state in p3.items():
        result = {}
        if len(np.unique(y)) == 2:
            score = predict(state["fault"], np.column_stack((z0, extra["telemetry_only"])), mode)
            result["fault"] = fault_metrics(y, score, keys)
        if cases:
            scores = [rank_scores(predict(state["root"], root_input(r["x"], r["candidate_logits"], r["anomaly_raw"]),
                                          mode), r["root"]) for r in cases]
            result["root"] = root_metrics(np.asarray(scores), roots)
        out["p3"][mode] = result
    return out


def split_contract(records, split, expected, inherited_keys, inherited_bundles):
    allowed = {m["name"] for m in expected["bundles"] if m["split"] == split}
    keys = {key(r["group_id"]) for r, _ in records}
    bundles = {r["source_bundle"] for r, _ in records}
    if keys & inherited_keys or bundles & inherited_bundles or bundles != allowed:
        raise ValueError(f"{split} overlaps inherited development or violates whole-bundle assignment")
    if len(records) != expected["split_counts"][split]["rows"]:
        raise ValueError(f"{split} row count differs from freeze")
    return keys, bundles


def main():
    if OUT.exists():
        raise FileExistsError("Fresh evaluation already started; never retry an opened Test")
    frozen = read(COLLECTION / "report.json")
    if frozen["status"] != "DATA FREEZE" or not (COLLECTION / "manifest.json").is_file():
        raise ValueError("Incomplete data freeze")
    if frozen["new_rows"] < 150:
        OUT.mkdir()
        write(OUT / "report.json", {"status": "NOT RUN", "reason": "<150 new rows", "test_opened": False})
        finish(OUT)
        status("C-fresh NOT RUN · dưới 150 dòng mới; Test-fresh vẫn khóa.")
        return
    torch.set_num_threads(1)
    lock = preflight()
    if lock != read(RUNS / "final-test-v1/configuration-lock.json"):
        raise ValueError("Frozen v2 checkpoint or code lineage changed")
    lock["fresh_inference_code_sha256"] = sha(ROOT / "scripts/evaluate_fresh_frozen_v2.py")
    lock["collection_report_sha256"] = sha(COLLECTION / "report.json")
    source = bundle_report(frozen)
    models = load_models()
    development = load_split("train") + load_split("validation")
    inherited_keys = {key(r["group_id"]) for r, _ in development}
    inherited_bundles = set(read(DATASET / "shared-dataset-manifest.json")["source_manifests_sha256"])
    records = dataset("validation-new", frozen)
    val_keys, val_bundles = split_contract(records, "validation-new", frozen, inherited_keys, inherited_bundles)
    if val_bundles & {m["name"] for m in frozen["bundles"] if m["split"] == "test-fresh"}:
        raise ValueError("Bundle appears in both new splits")
    validation = evaluate_new(records, models, source)
    OUT.mkdir()
    write(OUT / "configuration-lock.json", lock)
    write(OUT / "validation-new.json", validation)
    if not frozen["split_counts"]["test-fresh"]["rows"]:
        write(OUT / "report.json", {"status": "NOT RUN", "reason": "No Test-fresh rows",
                                    "test_opened": False, "validation_new": validation})
        finish(OUT)
        status("C-fresh NOT RUN · không có Test-fresh; đã lưu Validation-mới.")
        return
    write(OUT / "OPENED.json", {"time": datetime.now(TZ).isoformat(), "split": "test-fresh",
                                 "configuration_sha256": sha(OUT / "configuration-lock.json")})
    status("C-fresh OPENED · checkpoint v2 nguyên trạng; đọc Test-fresh một lần.")
    try:
        test_rows = dataset("test-fresh", frozen)
        split_contract(test_rows, "test-fresh", frozen, inherited_keys | val_keys, inherited_bundles | val_bundles)
        test = evaluate_new(test_rows, models, source)
    except Exception as exc:
        write(OUT / "report.json", {"status": "BLOCKED", "reason": str(exc), "test_opened": True,
                                    "retry_permitted": False, "validation_new": validation})
        finish(OUT)
        status("C-fresh BLOCKED · lỗi sau khi mở Test-fresh; không mở lại.")
        raise
    write(OUT / "report.json", {"status": "RAN", "scope": "development proxy; same scenario generator; Test-fresh",
                                 "validation_new": validation, "test_fresh": test,
                                 "test_opened": True, "train_again": False})
    finish(OUT)
    status("C-fresh RAN · Validation-mới và Test-fresh một lần, không train lại.")


if __name__ == "__main__":
    main()
