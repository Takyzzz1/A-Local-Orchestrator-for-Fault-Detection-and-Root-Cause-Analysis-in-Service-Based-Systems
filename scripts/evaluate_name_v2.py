"""Drive dev and locked one-pass external evaluation for the three name tools."""
import argparse
from collections import Counter
import csv
import datetime
import json
from pathlib import Path
from statistics import mean
import subprocess

import name_v2_candidates as c
import name_v2_metadata as d

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"runs/rcaeval-v2"
EXT1=BASE/"name-rule-external"
EXT2=BASE/"name-rule-external-2"
DEV=BASE/"name-rule-v2-dev"
LABEL_COMMIT="b535e95a6104899ad206facbb67a194d6377c32a"
LABEL_HASH="def15234fb10e2c2b7b8ada7365ef63a93279c9fab190276c4b3f6794c8b7456"
FREEZE=DEV/"FROZEN_V2.json"
LOCKED=(Path(__file__),Path(c.__file__),Path(d.__file__),
        ROOT/"scripts/build_external_name_catalog.py",ROOT/"scripts/name_rule_v1.py",
        ROOT/"scripts/name_rule_v2_mapping.json",ROOT/"scripts/name_v2_llm_prompt.txt")
FIRST_KEYS=dict(zip(("Spring PetClinic Microservices","Istio Bookinfo","TeaStore","DeathStarBench Social Network",
                     "DeathStarBench Hotel Reservation","eShopOnContainers"),("petclinic","istio","tea","dsb","dsb","eshop")))
SECOND_KEYS=dict(zip(("DeathStarBench Media Microservices","Stan's Robot Shop","PiggyMetrics","FTGO","Lakeside Mutual"),
                     ("dsb","robot","piggy","ftgo","lakeside")))
MODELS=("v2-rule","v2-llm")


def write_rows(path,rows):
    with path.open("x",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metrics(rows):
    truth=Counter(x["truth"] for x in rows)
    matrix=Counter((x["truth"],x["label"]) for x in rows)
    assigned=sum(x["label"]!="unknown" for x in rows)
    correct=sum(matrix[y,y] for y in c.CLASSES)
    return dict(n=len(rows),assigned=assigned,coverage=assigned/len(rows),
                assigned_accuracy=correct/assigned if assigned else None,
                accuracy=correct/len(rows),
                f1=mean(2*matrix[y,y]/(truth[y]+sum(matrix[z,y] for z in c.CLASSES))
                        for y in c.CLASSES if truth[y]),
                review=sum(x["review"] for x in rows),low_confidence=sum(x["low_confidence"] for x in rows),
                truth=truth,matrix=matrix)


def attr(rows):
    assigned=sum(x["label"]!="unknown" for x in rows)
    correct=sum(x["label"]==x["truth"] for x in rows)
    n=len(rows)
    return (n,assigned,correct,correct/n if n else None,correct/assigned if assigned else None)


def predict(cohort,rows,metadata,models,on_ready=None,journal=None):
    converted=[(r,d.feature(r,metadata)) for r in rows]
    output=[]
    with c.engine() as llm:
        if on_ready:
            on_ready()
        for i,(r,x) in enumerate(converted,1):
            common={"cohort":cohort,"system":r["system"],"service":x["name"],
                    "truth":r.get("label_L1",r.get("L1")),"ambiguous":int(r.get("ambiguous",0)),
                    "name_overlap":int(r.get("name_overlap",0)),"metadata_available":any(v for k,v in x.items() if k!="name")}
            for model in models:
                if model=="v2-rule":
                    result=c.rule(x)
                elif model=="v2-llm":
                    result=llm(x)
                else:
                    y,review=c.v1(x["name"])
                    result=c.result(y,"unknown" if y=="unknown" else "name",review)
                    result["low_confidence"]=False
                item=dict(common,model=model,**result)
                output.append(item)
                if journal:
                    journal.write(json.dumps(item)+"\n")
                    journal.flush()
            if i%20==0 or i==len(rows):
                print(cohort,i,"/",len(rows),flush=True)
    return output


def markdown_table(columns,rows):
    return ["| "+" | ".join(columns)+" |","|"+"|".join("---" for _ in columns)+"|",
            *["| "+" | ".join(map(str,row))+" |" for row in rows]]


def pct(value):
    return "—" if value is None else f"{value:.2%}"


def macro_system(results,key):
    values=[r[key] for r in results if r[key] is not None]
    return mean(values) if values else None


def summarize(output,path,external,candidate_commit=None):
    lines=["# External-2 v1/v2 evaluation" if external else "# v2 development results",""]
    lines.extend(["External-2 is evaluated once per candidate and per service. The sensitivity tables reuse the same predictions."
                  if external else "Development results on RCAEval dev and external-1. Scores may be optimistic.",
                  "","Unknown counts as a miss for accuracy and macro-F1. Macro-F1 averages reference-supported L1 classes.",
                  "LLM T2/T3/T4 are self-reported evidence tiers. V1 has name/unknown; rule T4 is default business.",
                  "Review and low-confidence may overlap with any assigned decision. Mean across systems uses equal system weights and omits cases where a metric is undefined.",
                  "Tier assigned accuracy conditions on predictions other than unknown. Tier accuracy includes all decisions."])
    if external:
        lines.extend(["","Frozen labels SHA-256: "+LABEL_HASH,"Labels commit: "+LABEL_COMMIT,
                      "Candidates commit: "+candidate_commit,
                      "Model: "+c.MODEL+" (temperature 0)"])
    for cohort in sorted({r["cohort"] for r in output}):
        rows=[r for r in output if r["cohort"]==cohort]
        subsets=[("All",rows)]
        if external:
            subsets+= [("Without ambiguous",[r for r in rows if not r["ambiguous"]]),
                       ("Without cross-repository name overlap",[r for r in rows if not r["name_overlap"]]),
                       ("Without either flag",[r for r in rows if not (r["ambiguous"] or r["name_overlap"])])]
        for caption,subset in subsets:
            lines.extend(["",f"## {cohort} - {caption}",""])
            for model in sorted({r["model"] for r in subset}):
                selection=[r for r in subset if r["model"]==model]
                sys=sorted({r["system"] for r in selection})
                groups=[(s,metrics([r for r in selection if r["system"]==s])) for s in sys]
                keys=("coverage","assigned_accuracy","f1","accuracy","review","low_confidence")
                avg={k:macro_system([x for _,x in groups],k) for k in keys}
                avg["n"]=len(selection)/len(groups)
                pooled=metrics(selection)
                groups += [("Mean across systems",avg),("Pooled",pooled)]
                lines.extend(["",f"### {model}",""])
                lines+=markdown_table(["System","N","Coverage","Assigned accuracy","Macro-F1","Accuracy","Review","Low confidence"],
                      [(s,f'{x["n"]:.2f}',pct(x["coverage"]),pct(x["assigned_accuracy"]),
                        f'{x["f1"]:.4f}',pct(x["accuracy"]),f'{x["review"]:.2f}',f'{x["low_confidence"]:.2f}') for s,x in groups])
                tiers=sorted({r["tier"] for r in selection}|({"T4"} if model=="v2-rule" else set()))
                lines+=["","#### Tier breakdown",""]
                tier_rows=[]
                for tier in tiers:
                    for s in (*sys,"Pooled"):
                        g=[r for r in selection if s=="Pooled" or r["system"]==s]
                        n,a,correct,acc,assigned_acc=attr([r for r in g if r["tier"]==tier])
                        tier_rows.append((s,tier,n,a,correct,pct(n/len(g)),pct(a/n if n else None),pct(acc),pct(assigned_acc)))
                    by_system=[]
                    for s in sys:
                        g=[r for r in selection if r["system"]==s]
                        n,a,k,acc,assigned_acc=attr([r for r in g if r["tier"]==tier])
                        by_system.append(dict(n=n,a=a,k=k,share=n/len(g),coverage=a/n if n else None,
                                              accuracy=acc,assigned_accuracy=assigned_acc))
                    means={k:macro_system(by_system,k) for k in by_system[0]}
                    tier_rows.append(("Mean across systems",tier,f'{means["n"]:.2f}',f'{means["a"]:.2f}',f'{means["k"]:.2f}',
                                      pct(means["share"]),pct(means["coverage"]),pct(means["accuracy"]),pct(means["assigned_accuracy"])))
                lines+=markdown_table(["System","Tier","N","Assigned","Correct","Share of system","Tier coverage","Tier accuracy","Assigned accuracy"],tier_rows)
                if model=="v2-rule":
                    n,_,correct,acc,_=attr([r for r in selection if r["tier"]=="T4"])
                    lines.extend(["",f"T4 default business: {correct}/{n} correct ({pct(acc)})."])
                lines+=["","#### Pooled confusion matrix",""]
                lines+=markdown_table(["Reference",*c.CLASSES,"unknown"],
                                      [(t,*[pooled["matrix"][t,p] for p in (*c.CLASSES,"unknown")]) for t in c.CLASSES])
                if external:
                    errors=[r for r in selection if r["label"]!=r["truth"]]
                    lines+=["","#### Incorrect or unknown decisions",""]
                    lines+=markdown_table(["System","Service","Reference","Prediction","Tier","Review","Low confidence","Ambiguous","Name overlap"],
                      [(r["system"],r["service"],r["truth"],r["label"],r["tier"],r["review"],r["low_confidence"],r["ambiguous"],r["name_overlap"]) for r in errors])
    path.write_text("\n".join(lines)+"\n",encoding="utf-8")


def dev(reuse_external1=None):
    DEV.mkdir(exist_ok=True)
    audit=d.read(BASE/"gnn0-clean-dev/IDENTITY_AUDIT.csv")
    rows=d.read(BASE/"gnn0-clean-dev/CLEAN_IDENTITIES.csv")
    devmeta=d.dev_features(audit)
    output=predict("RCAEval dev",rows,devmeta,MODELS)
    if reuse_external1:
        old=[r for r in d.read(reuse_external1) if r["cohort"]=="external-1 dev"]
        if len(old)!=170:
            raise ValueError("Incomplete external-1 development predictions")
        for r in old:
            for k in ("ambiguous","name_overlap"):
                r[k]=int(r[k])
            for k in ("metadata_available","review","low_confidence"):
                r[k]=r[k]=="True"
        output.extend(old)
    else:
        extrows=d.read(EXT1/"EXTERNAL_LABELS_v1.csv")
        extmeta=d.external_features(d.read(EXT1/"EXTERNAL_SYSTEMS.csv"),FIRST_KEYS)
        output.extend(predict("external-1 dev",extrows,extmeta,MODELS))
    assert len(output)==348
    write_rows(DEV/"PREDICTIONS.csv",output)
    summarize(output,DEV/"DEV_RESULTS.md",False)


def bytes_at(commit,path):
    return subprocess.check_output(["git","show",f"{commit}:{path.relative_to(ROOT).as_posix()}"],cwd=ROOT)


def freeze():
    manifest={"files":{p.relative_to(ROOT).as_posix():c.file_sha(p) for p in LOCKED},
              "model_id":c.MODEL,"model_sha256":c.WEIGHTS_SHA,"runtime_sha256":c.SERVER_SHA,
              "temperature":c.TEMPERATURE,"seed":c.SEED,"response_schema":c.SCHEMA,
              "scope":"development 89 + external-1 85; external-2 unavailable during development"}
    with FREEZE.open("x",encoding="utf-8") as f:
        json.dump(manifest,f,indent=2)
        f.write("\n")
    with FREEZE.with_suffix(".sha256").open("x",encoding="ascii") as f:
        f.write(c.file_sha(FREEZE)+"  "+FREEZE.name+"\n")


def external(commit):
    checksum=FREEZE.with_suffix(".sha256")
    for p in (FREEZE,checksum,*LOCKED):
        if p.read_bytes()!=bytes_at(commit,p):
            raise RuntimeError("Candidate is not identical to commit: "+str(p))
    if checksum.read_text().split()[0]!=c.file_sha(FREEZE):
        raise RuntimeError("Freeze checksum differs")
    manifest=json.loads(FREEZE.read_text(encoding="utf8"))
    for path,sha in manifest["files"].items():
        if c.file_sha(ROOT/path)!=sha:
            raise RuntimeError("Candidate checksum differs: "+path)
    path=EXT2/"EXTERNAL2_LABELS_v1.csv"
    if path.read_bytes()!=bytes_at(LABEL_COMMIT,path) or c.file_sha(path)!=LABEL_HASH:
        raise RuntimeError("External-2 labels do not match commit")
    marker=EXT2/"EVALUATION_v2.json"
    if marker.exists():
        raise FileExistsError("External-2 has already been opened for this evaluation")
    rows=d.read(path)
    systems=d.read(EXT2/"EXTERNAL2_SYSTEMS.csv")
    anchors={r["system"]:r["repo"]+"/blob/"+r["commit"]+"/"+r["manifest"]+"#L" for r in systems}
    if not all(r["evidence"].startswith(anchors[r["system"]]) for r in rows):
        raise ValueError("External-2 metadata is not from the committed evidence manifests")
    metadata=d.external_features(systems,SECOND_KEYS)

    def mark():
        with marker.open("x",encoding="utf-8") as f:
            json.dump(dict(timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),candidate_commit=commit,
                           label_commit=LABEL_COMMIT,labels_sha256=LABEL_HASH),f,indent=2)

    with (EXT2/"EVALUATION_v2_JOURNAL.jsonl").open("x",encoding="utf-8") as journal:
        output=predict("external-2",rows,metadata,(*MODELS,"name_rule_v1"),mark,journal)
    assert len(output)==210
    write_rows(EXT2/"PREDICTIONS_v2.csv",output)
    summarize(output,EXT2/"RESULTS_v2.md",True,commit)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("dev","freeze","external"))
    parser.add_argument("--commit")
    parser.add_argument("--reuse-external1",type=Path)
    args=parser.parse_args()
    if args.phase=="dev":
        dev(args.reuse_external1)
    elif args.phase=="freeze":
        freeze()
    else:
        external(args.commit)
