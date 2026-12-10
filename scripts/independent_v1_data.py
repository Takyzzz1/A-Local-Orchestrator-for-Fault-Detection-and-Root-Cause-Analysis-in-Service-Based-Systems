"""Development-only inputs and physical DKG/label audit for the independence study."""
import csv
import hashlib
import json
import shutil
from collections import Counter, defaultdict

import numpy as np
import torch

from evaluate_fresh_frozen_v2 import COLLECTION, anomaly_inputs
from split_v2_sprint_common import DATASET, ROOT, RUNS, counts, family, key, load_split, read, sha, status, write

OUT = RUNS / "independent-v1"
SEEDS = (1305, 1306, 1307, 1308, 1309)


def disk_guard():
    free = shutil.disk_usage(ROOT).free
    if free < 8_000_000_000:
        raise RuntimeError(f"DISK_STOP: {free} bytes free, below 8 GB")
    return free


def development():
    freeze = read(COLLECTION / "report.json")
    raw = (COLLECTION / "validation-new.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != freeze["files"]["validation-new"]:
        raise ValueError("Validation-new checksum changed")
    new = [json.loads(line) for line in raw.splitlines()]
    original_train, original_val = load_split("train"), load_split("validation")
    rows = original_train + original_val + [(r["history"], r["proposal"]) for r in new]
    split = np.array(["train-v2"] * len(original_train) + ["validation-v2"] * len(original_val) +
                     ["validation-new"] * len(new))
    source = read(DATASET / "report.json")
    source["source_manifests_sha256"].update({b["name"]: b["source_manifest_sha256"] for b in freeze["bundles"]})
    if len(rows) != 1508:
        raise ValueError(f"Unexpected development count: {len(rows)}")
    return rows, split, source


def graph_inputs(rows, source):
    torch.set_num_threads(1)
    return anomaly_inputs(rows, source)


def inventory():
    from evaluate_split_v2_test_once import load_models, preflight

    if preflight() != read(RUNS / "final-test-v1/configuration-lock.json"):
        raise ValueError("v2 configuration lock mismatch")
    a,b,rf,c,p3,base,seq = load_models()
    table = ["# Thông số huấn luyện checkpoint v2", "",
             "| Tầng | Kiến trúc / đầu vào | Optimizer / batch / epoch | Loss / hiệu chỉnh | Seed / số tham số |",
             "|---|---|---|---|---|"]
    params=lambda state: sum(v.numel() for v in state.values())
    table.append(f"| GNN0 | MLP 48, LayerNorm, ELU; spec shape + telemetry đích | AdamW lr 0,002; batch 32; 14 epoch cố định | CE cân bằng nghịch căn tần số; T={a['temperature']:.4f}; fallback={a['confidence']} | {SEEDS[:3]}; {params(a['weights'][0]):,} |")
    report=read(RUNS/"split-v2-gnn1-v1/report.json")
    for mode, state in b.items():
        cfg=state["config"]
        epoch=report["models"][mode]["selection"]["epoch"]
        table.append(f"| GNN1 {mode} | GATv2 hai head + GRU {cfg['hidden']}; ba cửa sổ và delta/slope/z-score | AdamW lr {cfg['lr']}, batch {cfg['batch']}, {epoch} epoch sau chọn inner | BCE pos_weight {cfg['weight']}; T={state['temperature']:.4f}; ngưỡng FAR {state['thresholds']} | {SEEDS[:3]}; {params(state['outer'][0]['state']):,} |")
    for name, model in (("P0",base[0]),("Sequential",seq[0])):
        table.append(f"| GNN2 {name} | RootGATv2 hidden 24 hai lớp, hai head; điểm GNN1, đồ thị và timing proxy | AdamW lr 0,002; một incident/batch; 20 epoch | Listwise CE; ensemble logit; không T/threshold | {SEEDS[:3]}; {sum(p.numel() for p in model.parameters()):,} |")
    table+=["","AdamW dùng weight decay mặc định 0,01. V2: split chuẩn hóa theo key, GNN0 5-fold Train OOF; GNN1 3-fold Train OOF chọn LR/width/pos_weight/batch và epoch theo AP, patience 4; GNN2 Train score từ GNN1 OOF; diagnostic score ranker dùng detector nested budget 4 epoch.","",
            "| Nhánh | Phụ thuộc đầu ra đã đo | Mã và checkpoint |","|---|---|---|",
            "| GNN0 | Không dùng đầu ra mô hình khác. Hybrid áp dụng resolver riêng. | scripts/train_split_v2_gnn0.py · split-v2-gnn0-v1/checkpoint.pt |",
            "| GNN1 | Không dùng GNN0/lớp làm feature; full/no_context khác context, cả ba dùng DKG có cutoff. | scripts/train_split_v2_gnn1.py · split-v2-gnn1-v1/{full,no_context,telemetry_only}.pt |",
            "| GNN2 P0 cũ | Dùng GNN1 OOF khi fit; held-out từ detector fit Train. | scripts/train_split_v2_gnn2.py · split-v2-gnn2-v1/checkpoint.pt |",
            "| Sequential cũ | GNN1 + lớp resolver, khi thiếu dùng GNN0 hiệu chỉnh và abstain. | scripts/train_split_v2_gnn2.py · split-v2-gnn2-v1/checkpoint.pt |",
            "| P3 cũ | Head fault nối raw GNN0/GNN1. Root nối logits lớp, GNN1 và năm feature DKG. | scripts/train_split_v2_fusion.py · mentor-protocol-p0-p3-v1/checkpoint.pt |",""]
    (OUT/"TRAINING_PARAMS.md").write_text("\n".join(table),encoding="utf-8")


def edge_audit(records, histories):
    support=defaultdict(Counter)
    total=Counter()
    for (row,_),frames in zip(records,histories,strict=True):
        observed=[]; n=0
        for frame in frames:
            if frame.edge_index.numel():
                e=frame.edge_index
                if int(e.min())<0 or int(e.max())>=len(frame.node_features):
                    raise ValueError("Edge endpoint outside cutoff graph")
                mask=torch.isin(e[0],frame.target_rows)|torch.isin(e[1],frame.target_rows)
                n+=int(mask.sum())
                observed.append(bool(mask.any()))
        one=Counter(rows=1,touching=int(n>0),target_edge_occurrences=n,touching_windows=sum(observed))
        total.update(one)
        support[row["target_entity_class"]].update(one)
    return {"rows":counts(records),"edge_counts":dict(total),"per_class":{k:dict(v) for k,v in sorted(support.items())}}


def fault_labels(rows, split, source):
    traces={}; manifests={}; cell=defaultdict(lambda:defaultdict(set))
    examples={}
    for (r,a),label in zip(rows,split,strict=True):
        if a["proposed_label"]!="fault":
            continue
        b=r["source_bundle"]
        folder=ROOT/"results"/b
        if b not in manifests:
            p=folder/"manifest.json"
            if sha(p)!=source["source_manifests_sha256"][b]:
                raise ValueError("Manifest mismatch")
            manifests[b]=read(p)
        p=folder/r["source_file"]
        if p not in traces:
            if sha(p)!=r["source_sha256"] or manifests[b]["files"][p.name]!=r["source_sha256"]:
                raise ValueError("Evidence checksum mismatch")
            traces[p]=read(p)
        trace=traces[p]
        injection=trace.get("injection") or {}
        candidates=[("injection."+k,injection.get(k)) for k in ("fault_type","scenario_id","intervention","type","kind")]
        candidates += [(k,trace.get(k)) for k in ("fault_type","scenario_id","intervention")]
        candidates += [("manifest.scenario_id",manifests[b].get("scenario_id"))]
        field, tag=next(((k,v) for k,v in candidates if isinstance(v,str) and v.strip()),("missing","untyped"))
        cls=r["target_entity_class"]
        cell[cls,tag]["train" if label=="train-v2" else "validation"].add(key(r["group_id"]))
        examples.setdefault((cls,tag),{"path":str(p.relative_to(ROOT)),"field":field})
    report=[]
    for (cls,tag),part in sorted(cell.items()):
        a,b=len(part["train"]),len(part["validation"])
        report.append({"class":cls,"fault_type":tag,"train_keys":a,"validation_keys":b,
                       "passes_20_10":a>=20 and b>=10 and tag!="untyped",**examples[cls,tag]})
    return report


def main():
    disk_guard()
    inventory()
    status("Independent-v1 0 RAN · đã xác minh checkpoint và bảng thông số/phụ thuộc thực tế.")
    rows, part, source=development()
    history, y, context, width=graph_inputs(rows,source)
    audit=edge_audit(rows,history)
    audit["policy"]="Exact UID and linked source manifest SHA; DkgEvidenceGraph snapshot scoped by split/group/as_of; build_entity_history requires observed_at <= available_at < cutoff and edge available_at < cutoff; both endpoints observed in window. Counts include distinct frames."
    audit["test_deferred"]="The remaining 557 already-seen Test rows are audited only during one-shot evaluation, after config lock."
    write(OUT/"dkg-development.json",audit)
    status(f"Independent-v1 1 RAN (development) · {audit['edge_counts']['touching']}/{len(rows)} dòng có cạnh chạm đích; audit Test đợi khóa.")
    labels=fault_labels(rows,part,source)
    eligible=[r for r in labels if r["passes_20_10"]]
    write(OUT/"fault-type-support.json",{"scope":"Label-only provenance; never used as feature","cells":labels,
                "eligible":eligible,"eligible_fault_types":sorted({x["fault_type"] for x in eligible}),
                "protocol":"20 Train-v2 and 10 pooled Validation keys minimum per class × fault type; provenance metadata may represent scripted scenario."})
    status(f"Independent-v1 2 RAN · {len(eligible)}/{len(labels)} ô loại lỗi đạt 20/10 group.")
    print(len(rows),audit["edge_counts"],[(r["class"],r["fault_type"]) for r in eligible])


if __name__ == "__main__":
    main()
