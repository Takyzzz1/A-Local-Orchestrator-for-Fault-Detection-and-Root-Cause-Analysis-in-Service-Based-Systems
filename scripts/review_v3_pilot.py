"""Run a declared blind rubric on the pilot's v2 development-only intersection."""
import json
from collections import Counter

from build_split_v2 import join_id,read_csv
from review_split_v2_blind import NOTICE, metrics, write_csv
from split_v2_sprint_common import ROOT,RUNS,finish,load_split,read,sha,status,write

OUT=RUNS/"independent-review-sample-v1/model-review-v2"
RUBRIC={
    "input":"Three ordered cutoff windows for the exact target. Hide identity, group, bundle, class, phase, witness and proposed label.",
    "direct":"Use the latest eligible functional probe in each window; deduplicate when comparing. Final-window explicit service success/failure or controlled direct-200/routed evidence wins.",
    "forced":"In absence of direct evidence, classify fault if the latest measured channel exceeds both earliest available and immediately preceding comparable windows by a fixed factor >= 1.5 and numeric delta >= 0.001. Otherwise normal. Keep confidence low: latency change is a heuristic, no causal or normality assertion.",
    "unclear":"Only missing comparable three-window measurements, conflicting tied latest probes, or invalid cutoff provenance; specify reason_type.",
    "root":"No class inferred without verified causal path; retain unclear reason if no causal evidence."
}


def evidence(h,trace):
    u=h["target_entity_id"]
    probes=[]
    for phase in trace.get("phases",{}).values():
        p=phase.get("earlier_probe",{})
        if p.get("uid")!=u:
            continue
        if p.get("direct_status")==200 or p.get("witness_status")==200:
            if "routed_status" in p and p["routed_status"] in (None,200,404,502,503):
                probes.append((p["observed_at"],p["available_at"],"routed_status",p["routed_status"]))
    for samples in trace.get("samples",{}).values():
        for p in samples[:-1]:
            if p.get("service_uid")==u and p.get("probe") in ("no_response","success"):
                probes.append((p["observed_at"],p["available_at"],"service_probe",p["probe"]))
    values=[]
    for w in h["windows"]:
        cutoff=w["cutoff"]
        entry=w["telemetry_by_entity"].get(u)
        eligible=[(a,k,v) for o,a,k,v in probes if cutoff-60<=o<=a<cutoff]
        latest=max((a for a,_,_ in eligible),default=None)
        values.append({"telemetry":entry["feature_values"] if entry and entry["observed_at"]<=entry["available_at"]<cutoff else {},
                       "latest_functional_probes":[[k,v] for a,k,v in eligible if a==latest]})
    return values


def decide(row):
    w=json.loads(row["windows"])
    probes=w[-1]["latest_functional_probes"]
    signs={v in (200,"success") for _,v in probes}
    reason_type=""
    if signs:
        if len(signs)>1:
            verdict,conf,reason_type="unclear","low","conflicting_tied_latest_probes"
        else:
            verdict,conf=("normal" if signs.pop() else "fault"),"medium"
        reason="Latest pre-cutoff functional evidence: "+json.dumps(probes)
    else:
        channels=sorted(set.intersection(*(set(x["telemetry"]) for x in w)))
        if not channels:
            verdict,conf,reason_type="unclear","low","no_comparable_three_window_channel"
            reason="No common numeric channel was available in all three cutoff windows."
        else:
            observed={k:[x["telemetry"][k] for x in w] for k in channels}
            spike=any(z[-1]-max(z[:-1])>=.001 and z[-1]>=1.5*max(z[:-1]) for z in observed.values())
            verdict,conf=("fault" if spike else "normal"),"low"
            reason="Forced proxy choice from three cutoff measurements: "+json.dumps(observed)
    return {"review_id":row["review_id"],"reviewer_verdict":verdict,"confidence":conf,"reason_type":reason_type,
            "evidence":reason,"reviewer_root_class":"unclear","root_reason_type":"no_verified_causal_path"}


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    pilot=RUNS/"independent-review-sample-v1"
    sample={join_id(a):a for a in read_csv(pilot/"review-sample.csv")}
    allowed={join_id(h):h for split in ("train","validation") for h,_ in load_split(split)}
    active=sorted(set(sample)&set(allowed))
    OUT.mkdir()
    write(OUT/"rubric-before-review.json",RUBRIC)
    traces={}
    blind=[]
    for i,k in enumerate(active):
        h=allowed[k]
        p=ROOT/"results"/h["source_bundle"]/h["source_file"]
        if p not in traces:
            raw=p.read_bytes()
            if sha(p)!=h["source_sha256"]:
                raise ValueError("Source checksum mismatch")
            traces[p]=json.loads(raw)
        blind.append({"review_id":f"r{i+1:03d}","windows":json.dumps(evidence(h,traces[p]))})
    write_csv(OUT/"review-blind.csv",blind)
    choices=[decide(r) for r in read_csv(OUT/"review-blind.csv")]
    write_csv(OUT/"review-model-v2.csv",choices)
    before=sha(OUT/"review-model-v2.csv")
    joined=[{**r,"proposed_label":sample[k]["proposed_label"],"witness_pointer":sample[k]["witness_pointer"]}
            for k,r in zip(active,choices,strict=True)]
    stat=metrics(joined)
    write_csv(OUT/"unblinded-comparison.csv",joined)
    write(OUT/"report.json",{"status":"RAN","scope":"development proxy; blind model rubric",
          "pilot_total":len(sample),"excluded_locked_test":len(sample)-len(active),
          "verdict_sha256_before_unblind":before,"all":stat,
          "unclear_reasons":dict(Counter(r["reason_type"] for r in choices if r["reason_type"]))})
    assert before==sha(OUT/"review-model-v2.csv")
    (OUT/"REPORT.md").write_text(NOTICE+f"\n\n[D] V2 chạy trên {len(active)} dòng giao với Train/Validation; loại {len(sample)-len(active)} dòng để bảo toàn khóa Test-carved. {stat['decided']} dòng có quyết định; agreement {stat['agreement']}, CI {stat['agreement_clopper_pearson_95']}. Forced choice confidence thấp chưa xác nhận nhãn.\n",encoding="utf-8")
    finish(OUT)
    status(f"V3 #5 RAN · rubric v2 khóa trước chạy; {stat['decided']}/{len(active)} verdict, giữ nguyên v1.")


if __name__=="__main__":
    main()
