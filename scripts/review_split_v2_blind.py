"""Apply a pre-cutoff evidence rubric to a blinded pilot before unblinding."""
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime

from scipy.stats import binomtest
from sklearn.metrics import cohen_kappa_score, confusion_matrix

from build_split_v2 import DATASET, ROOT, RUNS, TZ, join_id, key, read_csv, sha

PILOT=RUNS/"independent-review-sample-v1"
NOTICE="Duyệt bởi mô hình (cùng họ mô hình với quy trình sinh nhãn), chưa phải duyệt độc lập của người. Nhãn vẫn là proxy. Không dùng để tuyên bố ground truth."


def write_csv(path,rows):
    with path.open("x",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def blinded(history,trace,token):
    uid=history["target_entity_id"]
    windows=history["windows"]
    signals=[]
    for phase in trace.get("phases",{}).values():
        p=phase.get("earlier_probe",{})
        if p.get("uid")!=uid or "observed_at" not in p or "available_at" not in p:
            continue
        if not any(w["cutoff"]-60<=p["observed_at"]<=p["available_at"]<w["cutoff"] for w in windows):
            continue
        clean={k:p[k] for k in ("direct_status","routed_status","witness_status","create_admitted") if k in p}
        if clean:
            signals.append(clean)
    for samples in trace.get("samples",{}).values():
        for p in samples[:-1]:
            if p.get("service_uid")==uid and p.get("probe") in ("success","no_response") and any(
                    w["cutoff"]-60<=p["observed_at"]<=p["available_at"]<w["cutoff"] for w in windows):
                signals.append({"service_probe":p["probe"]})
    values=[]
    for w in windows:
        item=w["telemetry_by_entity"].get(uid)
        if item and item["observed_at"]<=item["available_at"]<w["cutoff"]:
            values.append(item["feature_values"])
    return {"review_id":token,"telemetry":json.dumps(values,sort_keys=True),
            "direct_pre_cutoff_probes":json.dumps(signals,sort_keys=True)}


def adjudicate(row):
    probes=json.loads(row["direct_pre_cutoff_probes"])
    evidence=[]
    for p in probes:
        control=p.get("direct_status")==200 or p.get("witness_status")==200
        if control and "routed_status" in p:
            status=p["routed_status"]
            if status in (200,404,502,503,None):
                evidence.append(("normal" if status==200 else "fault",p))
        elif p.get("service_probe") in ("success","no_response"):
            evidence.append(("normal" if p["service_probe"]=="success" else "fault",p))
    verdict="unclear"
    if evidence and len({v for v,_ in evidence})==1:
        verdict=evidence[0][0]
        reason="Phép đo chức năng theo UID trước cutoff: "+json.dumps(evidence[0][1],sort_keys=True)+"."
    elif evidence:
        reason="Các phép đo chức năng trước cutoff bất đồng: "+json.dumps(probes,sort_keys=True)+"."
    else:
        reason=f"Telemetry trước cutoff {row['telemetry']}; probe {row['direct_pre_cutoff_probes']}. Thiếu phép đo chức năng có đối chứng hoặc kỳ vọng chính sách."
    return {"review_id":row["review_id"],"reviewer_verdict":verdict,
            "confidence":"medium" if verdict!="unclear" else "low","evidence":reason,
            "identifiable_from_row":"yes" if verdict!="unclear" else "no","reviewer_root_class":"unclear",
            "root_evidence":"Telemetry chiếu theo thực thể và probe triệu chứng không định vị được nguyên nhân.",
            "alternatives":"[]","revised_after_unblinding":""}


def metrics(items):
    decided=[r for r in items if r["reviewer_verdict"]!="unclear"]
    verdict=[r["reviewer_verdict"] for r in decided]
    proxy=[r["proposed_label"] for r in decided]
    ok=sum(a==b for a,b in zip(verdict,proxy))
    ci=binomtest(ok,len(decided)).proportion_ci() if decided else None
    return {"n":len(items),"verdict":dict(Counter(r["reviewer_verdict"] for r in items)),
            "confidence":dict(Counter(r["confidence"] for r in items)),
            "unclear_fraction":1-len(decided)/len(items) if items else None,
            "decided":len(decided),"agree":ok,"agreement":ok/len(decided) if decided else None,
            "agreement_clopper_pearson_95":[ci.low,ci.high] if ci else None,
            "kappa":float(cohen_kappa_score(proxy,verdict)) if len(set(proxy+verdict))==2 else None,
            "matrix_proxy_by_verdict_normal_fault":confusion_matrix(proxy,verdict,labels=["normal","fault"]).tolist()}


def main():
    out=PILOT/"model-review"
    if out.exists():
        raise FileExistsError(out)
    sample=read_csv(PILOT/"review-sample.csv")
    assert len(sample)==210
    requested={join_id(r):r for r in sample}
    histories={}
    with (DATASET/"entity-histories.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r=json.loads(line)
            if join_id(r) in requested:
                histories[join_id(r)]=r
    assert len(histories)==210
    ids=sorted(histories,key=lambda identity:hashlib.sha256(repr(identity).encode()).digest())
    traces={}
    rows=[]
    for j,identity in enumerate(ids):
        h=histories[identity]
        p=ROOT/"results"/h["source_bundle"]/h["source_file"]
        if p not in traces:
            raw=p.read_bytes()
            assert hashlib.sha256(raw).hexdigest()==h["source_sha256"]
            traces[p]=json.loads(raw)
        rows.append(blinded(h,traces[p],f"r{j+1:03d}"))
    out.mkdir()
    write_csv(out/"review-blind.csv",rows)
    verdict=[adjudicate(r) for r in read_csv(out/"review-blind.csv")]
    write_csv(out/"review-model-v1.csv",verdict)
    frozen=sha(out/"review-model-v1.csv")
    fn_ids={join_id(r) for r in read_csv(RUNS/"critique-followup-v7/gnn1-fn-independent-review-queue.csv")}
    rank=read_csv(RUNS/"gnn1-gnn2-gnn0-context-v1/validation-predictions.csv")
    old_train={key(r["group_id"]) for r in histories.values() if r["split"]=="train"}
    # Ranking train keys come from the frozen case artifact, never from the pilot subset.
    import torch
    cases=torch.load(RUNS/"gnn1-gnn2-gnn0-context-v1/rank-cases.pt",map_location="cpu",weights_only=True)
    old_train={key(r["group_id"]) for r in cases["train"]}
    roots={(r["group_id"],r["root_entity_id"]) for r in rank if key(r["group_id"]) not in old_train}
    assert len(roots)==24
    joined=[]
    for identity,v in zip(ids,verdict,strict=True):
        p=requested[identity]
        root=(p["group_id"],p["target_entity_id"]) in roots and p["proposed_label"]=="fault"
        joined.append({**v,"proposed_label":p["proposed_label"],"class_proxy":p["target_entity_class"],
                       "source_file":p["source_file"],"source_sha256":p["source_sha256"],
                       "witness_pointer":p["witness_pointer"],"gnn1_false_negative":identity in fn_ids,
                       "unseen_key_root":root})
    assert sha(out/"review-model-v1.csv")==frozen
    write_csv(out/"unblinded-comparison.csv",joined)
    root=[r for r in joined if r["unseen_key_root"]]
    assert len(root)==24
    report={"status":"RAN","scope":"development proxy","created_at":datetime.now(TZ).isoformat(),
            "removed_columns":list(sample[0]),"visible_columns":list(rows[0]),"review_sha256_before_unblind":frozen,
            "all":metrics(joined),"gnn1_false_negatives":metrics([r for r in joined if r["gnn1_false_negative"]]),
            "unseen_key_root":{**metrics(root),"root_match":0,"root_identified":0,"two_supported_alternatives":0},
            "disagreements":[r for r in joined if r["reviewer_verdict"] not in ("unclear",r["proposed_label"])],
            "method":"Fixed conservative evidence rubric authored by the model. No retrospective verdict edits; no human adjudication."}
    (out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    a=report["all"]
    text=NOTICE+"\n\n# Pilot che nhãn\n\n"
    text+=f"[D] {a['n']} dòng, {a['decided']} quyết định, {a['unclear_fraction']:.1%} unclear. Agreement trên phần quyết định: {a['agree']}/{a['decided']}; CI {a['agreement_clopper_pearson_95']}; κ {a['kappa']}.\n\n"
    text+="[D] Rubric dùng telemetry và probe chức năng của đúng UID trước cutoff. Cột gốc, lớp, nguồn, ID nhóm, vị trí witness và thứ tự pha bị che. 24 incident root thiếu chứng cứ định vị nguyên nhân; 0 lớp root suy ra và 0 ca có hai thay thế được bằng chứng hỗ trợ. Agreement chỉ là mức đồng thuận với proxy.\n\n"
    text+="Ma trận, nhóm FN, root, bất đồng và định vị witness có trong [report.json](report.json) và [bảng nối sau duyệt](unblinded-comparison.csv).\n\n## Dòng cần xem\n\n"
    items=sorted(joined,key=lambda r:(r["reviewer_verdict"]=="unclear",
                                    r["reviewer_verdict"]==r["proposed_label"],not r["unseen_key_root"]))
    for r in [r for r in items if r["reviewer_verdict"]!=r["proposed_label"]][:15]:
        text+=f'- {r["review_id"]} · {r["reviewer_verdict"]} / {r["proposed_label"]} · `{r["witness_pointer"]}`.\n'
    (out/"REPORT.md").write_text(text,encoding="utf-8")
    (out/"manifest.json").write_text(json.dumps({"parent_sample_sha256":sha(PILOT/"review-sample.csv"),
         "files":{p.name:sha(p) for p in out.iterdir()}},indent=2)+"\n")
    print(a)


if __name__=="__main__":
    main()
