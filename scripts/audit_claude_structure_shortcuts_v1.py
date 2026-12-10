"""Structure/shortcut audit of gnn012-common-dkg-26-v1 (development-proxy diagnostic, not a Test).

Usage: python audit_claude_structure_shortcuts_v1.py <dataset_dir> <out_dir>
Reads entity-histories.jsonl + label-review.csv only. Writes report.json.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

ds, out = Path(sys.argv[1]), Path(sys.argv[2])
rows = [json.loads(l) for l in (ds / "entity-histories.jsonl").open(encoding="utf-8")]
lab = pd.read_csv(ds / "label-review.csv")
assert len(rows) == len(lab)
for r, (_, l) in zip(rows, lab.iterrows()):
    assert r["group_id"] == l.group_id and r["target_entity_id"] == l.target_entity_id
    assert abs(r["prediction_time"] - l.prediction_time) < 1e-3

report = {"status": "development_proxy_diagnostic_not_locked_test", "rows": len(lab)}

# 1. bundle structure
bund = lab.groupby("source_bundle").agg(
    splits=("split", lambda s: sorted(set(s))), classes=("target_entity_class", lambda s: sorted(set(s))),
    rows=("split", "size"))
report["bundles"] = {
    "count": int(len(bund)),
    "bundles_present_in_both_splits": int((bund.splits.map(len) == 2).sum()),
    "classes_per_bundle_min_max": [int(bund.classes.map(len).min()), int(bund.classes.map(len).max())],
    "bundle_class_sets": {k: v for k, v in bund.classes.items()}}

# 2. phase structure of labels
lab = lab.sort_values(["group_id", "target_entity_id", "prediction_time"])
lab["rank"] = lab.groupby(["group_id", "target_entity_id"]).cumcount()
lab["n"] = lab.groupby(["group_id", "target_entity_id"]).prediction_time.transform("size")
ct = pd.crosstab([lab.n, lab["rank"]], lab.proposed_label)
report["label_phase_structure"] = {
    "targets_with_3_rows": int((lab.n == 3).sum() // 3), "targets_with_1_row": int((lab.n == 1).sum()),
    "crosstab_n_rank_label": {f"n={a},rank={b}": {k: int(v) for k, v in r.items()} for (a, b), r in ct.iterrows()},
    "fault_fraction_by_class_unique_values": sorted({round(float(x), 3) for x in
        lab.groupby("target_entity_class").proposed_label.apply(lambda s: (s == "fault").mean())})}

# 3. non-semantic baselines for fault on Validation (train on Train only, no tuning)
F = []
for r, (_, l) in zip(rows, lab.sort_index().iterrows()):
    pass
lab0 = pd.read_csv(ds / "label-review.csv")
for r, (_, l) in zip(rows, lab0.iterrows()):
    w = r["windows"]; c = [x["cutoff"] for x in w]
    ents = [x["telemetry_by_entity"] for x in w]
    vals = [v for e in ents for t in e.values() for v in t["feature_values"].values()]
    lag = [x["cutoff"] - t["observed_at"] for x, e in zip(w, ents) for t in e.values()]
    F.append(dict(split=r["split"], y=int(l.proposed_label == "fault"),
                  pt_minus_c3=r["prediction_time"] - c[-1], c_gap1=c[1] - c[0], c_gap2=c[2] - c[1],
                  n0=len(ents[0]), n1=len(ents[1]), n2=len(ents[2]), nvals=len(vals),
                  vmean=float(np.mean(vals)) if vals else 0.0, vmax=float(max(vals)) if vals else 0.0,
                  lagmean=float(np.mean(lag)) if lag else 0.0))
d = pd.DataFrame(F)
tr, va = d[d.split == "train"], d[d.split == "validation"]
sets = {"timing_only": ["pt_minus_c3", "c_gap1", "c_gap2"], "counts_only": ["n0", "n1", "n2", "nvals"],
        "value_summary_only": ["vmean", "vmax", "lagmean"],
        "all_nonsemantic": [c for c in d.columns if c not in ("split", "y")]}
base = {}
for name, cols in sets.items():
    aucs, aps = [], []
    for seed in (0, 1, 2):
        m = RandomForestClassifier(300, min_samples_leaf=3, random_state=seed, n_jobs=-1).fit(tr[cols], tr.y)
        p = m.predict_proba(va[cols])[:, 1]
        aucs.append(roc_auc_score(va.y, p)); aps.append(average_precision_score(va.y, p))
    base[name] = {"roc_auc": float(np.mean(aucs)), "average_precision": float(np.mean(aps)), "features": cols}
report["gnn1_nonsemantic_fault_baselines_validation"] = {
    "prevalence": float(va.y.mean()), "models": base,
    "reference_gnn1_checkpoint": {"roc_auc": 0.8494, "average_precision": 0.7865},
    "note": "Trained on Train only, 3 RF seeds, no tuning. Shows harness/timing/count artifacts alone carry fault signal."}
out.mkdir(parents=True, exist_ok=True)
(out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps({k: report[k] for k in ("bundles", "label_phase_structure")}, indent=1)[:1500])
print(json.dumps({k: (v["roc_auc"], v["average_precision"]) for k, v in base.items()}))
