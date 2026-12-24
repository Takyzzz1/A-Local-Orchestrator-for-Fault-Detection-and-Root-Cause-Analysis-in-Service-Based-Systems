"""Phase 4X one-time sealed evaluation gate for the two locked cohorts."""

import argparse
import csv
import json
import math
import os
import shutil
from collections import defaultdict
from datetime import datetime, time, timedelta, timezone

import numpy as np
import pyarrow.parquet as pq
import torch
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from torch import nn

from build_cohort_26r2_processed import OUT as TIER_C, digest
from evaluate_cohort_26r import AMBIGUOUS, cutoff_row, interval, sha, threshold
from evaluate_cohort_gatv2 import DEFAULT, FAR, SEEDS, batch_frames, make_frame, read_26r, save, scale_parameters, telemetry
from initialize_cohort_26r import COHORT, ROOT, RUN, family, row_key
from logrca.training.cohort_gatv2 import GATv2Config, GATv2SnapshotHead
from pretrain_phase4x_gatv2 import pretrain, supervised
from recover_cohort_26r_topology import snapshot_edges
from repair_cohort_26r2_features import PATCH, read_repaired_26r2
from try_phase4x_features import features
from tune_phase4x_gatv2 import fit_modified, select_asha

BASE = RUN / "phase4x"
FREEZE = BASE / "freeze"
OPEN = BASE / "holdout"
VN = timezone(timedelta(hours=7))
USE_T2_WINDOW = False
ELIGIBLE = ("drop_missing", "causal_center", "dynamics", "ssl", "dro", "asha")
PIPELINE = (
    "scripts/freeze_phase4x_holdouts.py", "scripts/pretrain_phase4x_gatv2.py",
    "scripts/tune_phase4x_gatv2.py", "scripts/try_phase4x_features.py",
    "scripts/recover_cohort_26r_topology.py", "scripts/evaluate_cohort_gatv2.py",
    "scripts/repair_cohort_26r2_features.py", "src/logrca/training/cohort_gatv2.py",
)


def clock():
    return datetime.now(VN)


def require_time():
    now = clock()
    start, stop = (time(15,30), time(16,30)) if USE_T2_WINDOW else (time(14,30), time(15,30))
    if USE_T2_WINDOW:
        proof = BASE/"T2_PASSED_1200.json"
        if not proof.is_file() or json.loads(proof.read_text())["verified_eligible"] < 100:
            raise RuntimeError("The deferred T3 window requires a passed T2 noon gate")
    if now.date().isoformat() != "2026-12-05" or not start <= now.time() < stop:
        raise RuntimeError("This one-time operation is authorized only in its scheduled Vietnam time window")
    if shutil.disk_usage(ROOT).free < 6_000_000_000:
        raise RuntimeError("Workspace disk below the 6 GB stop floor")
    return now


def frozen_inputs():
    protocol = RUN / "preregistered.json"
    v2 = RUN / "preregistered-v2.json"
    checks = [(protocol, RUN/"PREREGISTERED_SHA256.txt"), (v2, RUN/"PREREGISTERED_V2_SHA256.txt"),
              (PATCH, RUN/"PREREGISTERED_V2_FEATURES_SHA256.txt")]
    for file, hashes in checks:
        if digest(file) != hashes.read_text().split()[0]:
            raise ValueError("Protocol digest mismatch")
    return json.loads(protocol.read_text()), json.loads(v2.read_text()), json.loads(PATCH.read_text())


def train_base(histories, truth, width, seed, cfg=DEFAULT):
    torch.manual_seed(seed)
    scale = scale_parameters(histories)
    batch = batch_frames(histories, scale)
    model = GATv2SnapshotHead(batch[0].node_features.shape[1], width, cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=.005)
    y = torch.from_numpy(truth)
    for _ in range(12):
        opt.zero_grad(set_to_none=True)
        scores = model(batch, allow_isolated_batch=True)
        loss = (nn.functional.cross_entropy(scores, y.long()) if width > 1 else
                nn.functional.binary_cross_entropy_with_logits(scores[:, 0], y.float()))
        loss.backward()
        opt.step()
    return model.eval(), scale


def select_candidate(fault, families, rows):
    from try_phase4x_features import MODES, acceptance
    baseline_csv = RUN/"phase3c/26r-lofo/oof.csv"
    paths = [("p0", baseline_csv, json.loads(baseline_csv.with_name("metrics.json").read_text())["oof_sha256"])]
    for name in ELIGIBLE:
        path = BASE/name/"metrics.json"
        if path.exists():
            report = json.loads(path.read_text())
            paths.append((name, path.with_name("oof.csv"), report["oof_sha256"]))
    accepted = "p0"
    current = None
    decisions = []
    for name, path, expected in paths:
        if digest(path) != expected:
            raise ValueError(f"OOF hash mismatch: {path}")
        with path.open(newline="", encoding="utf-8") as stream:
            table = {row_key(row): row for row in csv.DictReader(stream)}
        scores = {mode: np.array([float(table[row_key(row)][f"{mode}_fault_logit"]) for row in rows])
                  for mode in MODES}
        if current is None:
            current, current_path = scores, path
            continue
        result = acceptance(fault, current, scores, families, "fault")
        decisions.append({"variant": name, "reference": accepted, **result})
        if result["accepted"]:
            accepted, current, current_path = name, scores, path
    return accepted, current["graph"], current_path, decisions


def freeze():
    require_time()
    frozen_inputs()
    if (OPEN/"OPENED.json").exists() or FREEZE.exists():
        raise FileExistsError("An existing freeze/open attempt requires manual provenance review")
    hist, classes, kind, fault, families, _, rows = read_26r()
    c, scores, path, decisions = select_candidate(fault, families, rows)
    kind_cfg = DEFAULT
    fault_cfg = DEFAULT
    fault_hist = [features(row, frames, c) for row, frames in zip(rows, hist)] if c in {
         "drop_missing", "causal_center", "dynamics"} else hist
    external, ext_classes = read_repaired_26r2()
    aux = [history for _, history, _ in external]
    ext_y = torch.cat([labels for _, _, labels in external]).numpy()
    ext_scale = scale_parameters(aux)
    scale = scale_parameters(fault_hist)
    if c == "asha":
        inner = list(GroupKFold(3).split(families, groups=families))
        fault_cfg, _ = select_asha(hist, fault, inner, "fault", 1)
    FREEZE.mkdir(parents=True)
    hashes = {}
    for seed in SEEDS:
        kind_model, kind_scale = train_base(hist, kind, len(classes), seed)
        ext_model, _ = train_base(aux, ext_y, len(ext_classes), seed)
        if c == "ssl":
            pre = pretrain([(hist,scale),(aux,ext_scale)], seed, "graph")
            frame = batch_frames(hist, scale)
            fault_model = supervised(frame, frame, fault, pre, "fault", 1, seed, "graph", model_only=True)
        elif c == "dro":
            fault_model = fit_modified(hist, hist, fault, families, classes, seed, "graph", "dro", model_only=True)
        else:
            fault_model, _ = train_base(fault_hist, fault, 1, seed, fault_cfg)
        for name, m, s, labels, cfg, present in (
            ("26r-kind", kind_model, kind_scale, classes, kind_cfg, sorted(set(kind.tolist()))),
            ("26r-fault", fault_model, scale, ["fault"], fault_cfg, [0]),
            ("26r2-kind", ext_model, ext_scale, ext_classes, DEFAULT, sorted(set(ext_y.tolist()))),
        ):
            dest = FREEZE/f"{name}-{seed}.pt"
            torch.save({"state_dict": m.state_dict(), "scale": s, "classes": labels, "config": vars(cfg),
                        "input_width": m.input.in_features, "present": present, "seed": seed}, dest)
            hashes[dest.name] = digest(dest)
    save(FREEZE/"manifest.json", {"frozen_at": clock().isoformat(), "original_protocol_sha256": digest(RUN/"preregistered.json"),
         "v2_protocol_sha256": digest(RUN/"preregistered-v2.json"), "v2_feature_amendment_sha256": digest(PATCH),
         "selected_fault_variant": c, "evaluated_fault_selection_rounds": decisions,
         "thresholds": {str(far): threshold(scores,fault,far) for far in FAR}, "threshold_source_oof_sha256": digest(path),
         "threshold_warning": "Family-held dev OOF calibration. Calibration transfer to the refit is evaluated as-is.",
         "architecture": "GATv2Conv", "seeds": SEEDS, "checkpoints": hashes,
         "pipeline_sha256": {file: digest(ROOT/file) for file in PIPELINE},
         "no_eligible_tasks": ["GNN2", "GNN-P", "GNN3", "End-to-end"],
         "excluded_from_main_selection": "P2/P3 have two tool heads only. Full mentor comparison remains unavailable."})


def verified(path, hash_value):
    blob = path.read_bytes()
    if sha(blob) != hash_value:
        raise ValueError(f"Sealed artifact digest mismatch: {path.name}")
    return blob


def open_26r(protocol):
    sealed = COHORT/"partition/sealed"
    payload = {name: verified(sealed/name, protocol["partition_sha256"][f"sealed/{name}"])
               for name in ("entity-histories.jsonl","label-review.csv","keys.jsonl")}
    rows = [cutoff_row(json.loads(line)) for line in payload["entity-histories.jsonl"].splitlines()]
    keys = {tuple(json.loads(line)) for line in payload["keys.jsonl"].splitlines()}
    labels = {row_key(row): row for row in csv.DictReader(payload["label-review.csv"].decode().splitlines())}
    if keys != set(labels) or keys != {row_key(row) for row in rows}:
        raise ValueError("Sealed key alignment mismatch")
    graphs=[]
    for row in rows:
        frames=[]
        for w in row["windows"]:
            entries=w["telemetry_by_entity"]
            frames.append(make_frame(telemetry(entries), entries,
                          [(a,b) for a,b,_ in snapshot_edges(w)], [row["target_entity_id"]]))
        graphs.append(tuple(frames))
    return rows, graphs, np.array([labels[row_key(row)]["proposed_label"]=="fault" for row in rows])


def open_26r2(protocol, amendment):
    manifest_path = TIER_C/"manifest.json"
    if digest(manifest_path) != protocol["cohort_manifest_sha256"]:
        raise ValueError("v2 cohort manifest changed")
    manifest=json.loads(manifest_path.read_text())
    for filename in ("nodes.parquet","edges.parquet","keys.jsonl"):
        if digest(TIER_C/"sealed"/filename) != manifest["partition_sha256"][f"sealed/{filename}"]:
            raise ValueError("v2 sealed digest mismatch")
    groups=defaultdict(list)
    nodes=pq.read_table(TIER_C/"sealed/nodes.parquet").to_pylist()
    by_id={r["entity_id"]:r for r in nodes}
    for row in nodes:
        groups[row["repository_family"]].append(row)
    edges=defaultdict(list)
    for edge in pq.read_table(TIER_C/"sealed/edges.parquet").to_pylist():
        edges[edge["group_id"]].append((edge["source_entity_id"],edge["target_entity_id"]))
    raw_path=ROOT/"data/processed/unified-v8/observations.parquet"
    if digest(raw_path)!=amendment["unified_observations_sha256"]:
        raise ValueError("v2 unified observation source changed")
    obs=pq.read_table(raw_path,columns=["entity_id","collection_group_id","values","observation_mask"],
                  filters=[("signal_kind","=","declarative_manifest_structure"),("entity_id","in",list(by_id))]).to_pylist()
    derived={}
    channels=[name.removeprefix("observation.") for name in amendment["features"]]
    for rec in obs:
        uid=rec["entity_id"]
        if by_id[uid]["repository_family"]!=rec["collection_group_id"]:
            raise ValueError("v2 sealed shape identity mismatch")
        values,masks=dict(rec["values"]),dict(rec["observation_mask"])
        mask=[masks.get(k)=="observed" and type(values.get(k)) in (int,float) and math.isfinite(values[k]) for k in channels]
        data=[values[k] if flag else 0.0 for k,flag in zip(channels,mask)]+mask
        if uid in derived and data!=derived[uid]:
            raise ValueError("v2 shape identity has conflicting values")
        derived[uid]=data
    histories=[]
    labels=[]
    for group in sorted(groups):
        ids=[row["entity_id"] for row in groups[group]]
        labels.extend(row["kind"] for row in groups[group])
        x=torch.tensor([derived.get(uid,[0.]*(len(channels)*2)) for uid in ids],dtype=torch.float32)
        histories.append((make_frame(x,ids,edges[group],ids),))
    return labels,histories,len(groups)


def predict(histories, prefix):
    batch = []
    for seed in SEEDS:
        checkpoint = torch.load(FREEZE/f"{prefix}-{seed}.pt", map_location="cpu", weights_only=True)
        classes = checkpoint["classes"]
        model = GATv2SnapshotHead(checkpoint["input_width"],len(classes),GATv2Config(**checkpoint["config"]))
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        with torch.inference_mode():
            scores = model(batch_frames(histories,checkpoint["scale"]), allow_isolated_batch=True)
            scores[:, sorted(set(range(len(classes))) - set(checkpoint["present"]))] = -torch.inf
            batch.append(scores.numpy())
    return classes,np.mean(batch,axis=0)


def evaluate():
    now=require_time()
    protocol,v2,amendment=frozen_inputs()
    manifest_path=FREEZE/"manifest.json"
    frozen=json.loads(manifest_path.read_text())
    for name, expected in frozen["pipeline_sha256"].items():
        if digest(ROOT/name) != expected:
            raise ValueError("Frozen pipeline source changed")
    for name,h in frozen["checkpoints"].items():
        if digest(FREEZE/name)!=h:
            raise ValueError("Checkpoint hash mismatch")
    for key,path in (("original_protocol_sha256",RUN/"preregistered.json"),
                     ("v2_protocol_sha256",RUN/"preregistered-v2.json"),("v2_feature_amendment_sha256",PATCH)):
        if frozen[key]!=digest(path):
            raise ValueError("Freeze protocol changed")
    OPEN.mkdir(parents=True,exist_ok=True)
    with (OPEN/"OPENED.json").open("x",encoding="utf-8") as f:
        json.dump({"started":now.isoformat(),"opener":os.environ.get("USERNAME","unknown"),
                   "model_manifest_sha256":digest(manifest_path),"scope":["COHORT-26R","COHORT-26R2"]},f,indent=2)
        f.flush()
        os.fsync(f.fileno())
    def partition_marker(name, order):
        with (OPEN/f"OPENED-{name}.json").open("x",encoding="utf-8") as stream:
            json.dump({"opened_at":clock().isoformat(),"scope":name,"legacy_order":order,
                       "model_manifest_sha256":digest(manifest_path)},stream,indent=2)
            stream.flush()
            os.fsync(stream.fileno())

    partition_marker("26r",1)
    rows, hist, fault = open_26r(protocol)
    cfg=frozen["selected_fault_variant"]
    fault_hist=[features(row,frame,cfg) for row,frame in zip(rows,hist)] if cfg in {
         "drop_missing","causal_center","dynamics"} else hist
    classes, kind=predict(hist,"26r-kind")
    kind_pred=np.array(classes)[kind.argmax(1)]
    _, anomaly=predict(fault_hist,"26r-fault")
    anomaly=anomaly[:,0]
    truth = np.array([row["target_entity_class"] for row in rows])
    report_labels = json.loads((COHORT/"shared-dataset-manifest.json").read_text())["class_scope"]
    readable = sorted(set(report_labels)-AMBIGUOUS)
    hard = sorted(AMBIGUOUS)
    kinds = {}
    for name, scope in (("readable_20", readable), ("ambiguous_6", hard)):
        mask = np.isin(truth, scope)
        kinds[name] = {"rows": int(mask.sum()), "raw_macro_f1": float(f1_score(
            truth[mask], kind_pred[mask], labels=scope, average="macro", zero_division=0)) if mask.any() else None}
    families = np.array([family(row["source_bundle"]) for row in rows])
    groups = [np.flatnonzero(families==f) for f in sorted(set(families))]
    rng = np.random.default_rng(1305)
    draws = []
    for _ in range(2000):
        ids = np.concatenate([groups[i] for i in rng.integers(len(groups),size=len(groups))])
        if len(set(fault[ids])) == 2:
            draws.append(roc_auc_score(fault[ids], anomaly[ids]))
    points = {}
    for far in FAR:
        alerts=anomaly>frozen["thresholds"][str(far)]
        points[str(far)]={"realized_far":float(alerts[~fault].mean()) if any(~fault) else None,
                         "recall":float(alerts[fault].mean()) if any(fault) else None}
    partition_marker("26r2",2)
    y, graphs, repos=open_26r2(v2,amendment)
    c,pred=predict(graphs,"26r2-kind")
    yhat=np.array(c)[pred.argmax(1)]
    save(OPEN/"metrics.json",{"opened_at":now.isoformat(),"completed_at":clock().isoformat(),
           "model_manifest_sha256":digest(manifest_path),
           "26r":{"rows":len(rows),"families":len({family(row["source_bundle"]) for row in rows}),
                  "graph_provenance":"tier-derived-from-verified-file","fault_positive":int(fault.sum()),
                  "raw_kind_accuracy":float(np.mean(truth==kind_pred)),"validated_hybrid":"NOT ESTIMABLE; independent resolver absent",
                  "kind_subgroups": kinds,
                  "fault_auc":float(roc_auc_score(fault,anomaly)) if len(set(fault))==2 else None,
                  "fault_auc_family_bootstrap":interval(draws),"far":points,
                  "interpretation":"Three held families; indicative evaluation only."},
           "26r2":{"rows":len(y),"repository_families":repos,"graph_provenance":"tier-C",
                   "kind_accuracy":float(np.mean(np.array(y)==yhat)),
                   "kind_macro_f1":float(f1_score(y,yhat,labels=c,average="macro",zero_division=0)),
                   "fault":"NOT RUN"}})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","open"))
    parser.add_argument("--t2-window",action="store_true")
    args=parser.parse_args()
    global USE_T2_WINDOW
    USE_T2_WINDOW = args.t2_window
    torch.set_num_threads(2)
    freeze() if args.action=="freeze" else evaluate()


if __name__=="__main__":
    main()
