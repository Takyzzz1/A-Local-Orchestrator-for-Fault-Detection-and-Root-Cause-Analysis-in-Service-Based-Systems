"""Render sealed LogRCA metrics into the manuscript. No model fitting."""
import csv
import hashlib
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import softmax

ROOT=Path(__file__).resolve().parents[1]
P=ROOT/"docs/paper"
R=ROOT/"results/gnn012-common-dkg-26-v1/runs"
S=R/"paper-submission-v1/snapshot/FINAL_RESULTS_2026-12-04.md"
A="independent-audit-v1"
I="independent-v1"
T="relation-type-v1"
SOURCES={}
LEDGER=[]


def source(name):
    p=S if name=="FINAL" else ROOT/name[5:] if name.startswith("ROOT:") else R/name
    rel=p.relative_to(ROOT).as_posix()
    if rel not in SOURCES:
        SOURCES[rel]=(f"S{len(SOURCES)+1:02d}",hashlib.sha256(p.read_bytes()).hexdigest())
    return p,SOURCES[rel][0]


def load(name):
    return json.loads(source(name)[0].read_bytes())


def get(d,keys):
    for k in keys.split("/") if isinstance(keys,str) else keys:
        d=d[int(k)] if isinstance(d,list) else d[k]
    return d


def val(name,keys,ci=None):
    d=load(name); x=get(d,keys)
    text=str(x) if isinstance(x,int) else f"{x:.3f}"
    if ci:
        lo,hi=get(d,ci)
        assert lo<=x<=hi,(name,keys,x,lo,hi)
        text+=f" [{lo:.3f}, {hi:.3f}]"
    LEDGER.append([text,source(name)[0].relative_to(ROOT).as_posix(),keys,ci or ""])
    return text


def table(name,header,rows):
    with (P/"tables"/f"{name}.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f);w.writerow(header);w.writerows(rows)
    return "\n".join("| "+" | ".join(map(str,r))+" |" for r in [header,["---"]*len(header),*rows])


def save(fig,name):
    fig.savefig(P/"figures"/f"{name}.png",dpi=300,bbox_inches="tight")
    plt.close(fig)


def figref(name,caption):
    return f"![{caption}](figures/{name}.png)\n\n{caption}"


def chart(name,series,labels,metric):
    fig,ax=plt.subplots(figsize=(8,2.7 if len(labels)<8 else 3.0))
    x=np.arange(len(labels))
    for j,(group,p) in enumerate(series.items()):
        y=np.array([q[0] for q in p]); ci=np.array([q[1] for q in p])
        color=("#0072B2","#D55E00")[j]
        error=np.maximum(0,np.vstack((y-ci[:,0],ci[:,1]-y)))
        if name=="cv":
            ax.bar(x+(j-.5)*.30,y,width=.28,yerr=error,label=group,color=color,capsize=3)
        else:
            ax.errorbar(x+(j-.5)*.16,y,yerr=error,fmt=("o","s")[j],label=group,color=color,capsize=3)
    ax.set_xticks(x,labels,rotation=28 if len(labels)>5 else 0,ha="right" if len(labels)>5 else "center")
    ax.set(ylabel=metric+" (0–1)",ylim=(0,1.03))
    ax.grid(axis="y",alpha=.2); ax.legend(frameon=False,ncol=2)
    fig.tight_layout();save(fig,name)


def point(name,prefix,metric):
    x=get(load(name),prefix)
    return x["model"][metric],x["model_ci95"][metric]


def ablate(task,metric,modes,labels):
    series={}; rows=[]
    for protocol,label in (("key-repeat-1","Key"),("leave-family-out","LOFO")):
        name=f"{A}/{task}-ablate/{protocol}.json"; d=load(name); series[label]=[]
        for mode in modes:
            actual=mode if mode in d["metrics"] else "full_replay" if mode.startswith("drop_") else "availability_only"
            q=f"metrics/{actual}"
            series[label].append(point(name,q,metric))
            rows.append([label,mode,val(name,"support/rows"),val(name,f"{q}/model/{metric}",f"{q}/model_ci95/{metric}")])
    chart(task,series,labels,metric)
    return table(task+"_ablation",["Outer","Biến thể","n","Điểm [CI]"],rows)


def exhibits():
    o={}
    fig,ax=plt.subplots(figsize=(8,1.6)); ax.axis("off")
    for x,text in zip((.10,.36,.63,.89),("Quan sát\ntrước cutoff","DKG và GNN0\nresolver / model","GNN1\nđiểm lỗi","GNN2\nhạng ứng viên")):
        ax.text(x,.64,text,ha="center",va="center",transform=ax.transAxes,
                bbox=dict(boxstyle="round,pad=.4",fc="#e8f1f8",ec="#0072B2"))
    for x in (.19,.45,.72):
        ax.annotate("",xy=(x+.08,.64),xytext=(x,.64),xycoords="axes fraction",arrowprops={"arrowstyle":"->"})
    ax.text(.5,.17,"P0 huấn luyện độc lập từng tác vụ. Các phương án ghép tầng được chấm riêng.",ha="center",transform=ax.transAxes)
    save(fig,"pipeline")
    o["PIPE"]=figref("pipeline","Hình 1. Sơ đồ kiến trúc và luồng bằng chứng, không biểu diễn điểm đo.")
    d=f"{I}/dkg-development.json"
    classes=[(k,int(val(d,f"per_class/{k}/rows"))) for k in load(d)["per_class"]]
    families={}
    for record in load(f"{I}/gnn0/lineage.json")["entries"]:
        k=re.sub(r"-v\d+$","",record["bundle"]);families[k]=families.get(k,0)+1
    fig,axes=plt.subplots(1,2,figsize=(8,4.25))
    for ax,data,title in zip(axes,[classes,list(families.items())],["Lớp đích","Họ bundle"]):
        data=sorted(data,key=lambda x:x[1]);ax.barh(range(len(data)),[x[1] for x in data],color="#0072B2")
        ax.set_yticks(range(len(data)),[x[0].removeprefix("gnn12-").replace("-dynamic-history","") for x in data],fontsize=6)
        ax.set(xlabel="Số lịch sử",title=title)
    fig.tight_layout();save(fig,"distribution")
    table("distribution_class",["Lớp","n"],classes);table("distribution_family",["Họ","n"],list(families.items()))
    o["DIST"]=figref("distribution","Hình 2. [D] Số đếm theo lớp và họ, 1.508 lịch sử development. Không áp dụng CI lấy mẫu cho số đếm toàn vùng.")
    rows=[]; series={"Key":[],"LOFO":[]}; labels=[]
    for task,m in (("gnn0","macro_f1"),("gnn1","auc"),("gnn2","hit_at_1")):
        labels.append(task.upper()+" "+m)
        for protocol,label in (("key-repeat-1","Key"),("key-repeat-2","Key 2"),("key-repeat-3","Key 3"),("leave-family-out","LOFO")):
            p=f"{A}/{task}-tune/{protocol}.json"; d=load(p)
            if label in series: series[label].append(point(p,"metrics/retrained",m))
            rows.append([task+" "+m,label,val(p,"support/rows"),*[val(p,f"metrics/{z}/model/{m}",f"metrics/{z}/model_ci95/{m}") if z in d["metrics"] else "—" for z in ("retrained","rf","mlp")]])
    o["MAIN"]=table("main_cv",["Tầng / thước đo","Outer","n","Mô hình","RF","MLP"],rows)
    chart("cv",series,labels,"Điểm theo tác vụ")
    o["CVFIG"]=figref("cv","Hình 3. [D] Key lượt đầu và LOFO. GNN0/GNN1 n=1.508 lịch sử, GNN2 n=227 incident. CI 95% theo key.")
    m=["full_replay","no_edges","topology_only","degree_preserving","within_key_permuted","availability_with_topology","drop_relation_type","drop_explicit_neighbor_class"]
    o["DKG"]=ablate("gnn0","macro_f1",m,["Full","Bỏ cạnh","Topology","Xáo cạnh","Xáo nhãn","Có/thiếu","Bỏ kiểu","Bỏ lớp"])
    o["DKGFIG"]=figref("gnn0","Hình 4. [D] Ablation DKG, key và LOFO trên 1.508 dòng. CI 95% theo key.")
    ctx=["authorization","config_consumer","route_controller_health","rbac_structure","dependency_check","joint_probe"]
    m=["full_replay",*[f"{a}_{b}" for a in ("drop","only") for b in ctx]]
    o["CTX"]=ablate("gnn1","auc",m,["Full",*[f"{a} {b}" for a in ("Bỏ","Chỉ") for b in ("Auth","Config","Health","RBAC","Dep","Joint")]])
    o["CTXFIG"]=figref("gnn1","Hình 5. [D] AUC context theo key và LOFO, n=1.508. CI 95% theo key.")
    rows=[]
    for protocol,label in (("key-repeat-1","Key"),("leave-family-out","LOFO")):
        p=f"{T}/{protocol}/report.json"; d=load(p)
        for mode in d["results"]:
            rows.append([label,mode,*[val(p,f"results/{mode}/model/{m}",f"results/{mode}/model_ci95/{m}") for m in ("accuracy","macro_f1")]])
        table("hard_f1_"+label,["Biến thể",*d["hard_classes"]],
              [[m,*[val(p,f"results/{m}/hard_f1/{c}") for c in d["hard_classes"]]] for m in d["results"]])
        table("confusion_"+label,["Biến thể","Lớp thật",*d["hard_classes"],"Ngoài sáu lớp"],
              [[m,c,*x["hard_matrix"][i],x["hard_outside"][i]] for m,x in d["results"].items() for i,c in enumerate(d["hard_classes"])])
    o["REL"]=table("relations",["Outer","Biến thể","Accuracy [CI]","Macro-F1 [CI]"],rows)
    rows=[]
    for protocol,label in (("key-repeat-1","Key"),("leave-family-out","LOFO")):
        p=f"{A}/strict-family-hybrid/{protocol}.json"
        for c in load(p)["cells"]:
            # Cell names contain a slash, so keep that segment intact.
            q=["cells",c]
            rows.append([label,c.replace("resolver_","").replace("fallback_",""),val(p,q+["n"]),val(p,q+["accuracy"])])
    o["HYB"]=table("hybrid",["Outer","Resolver / fallback","n","Accuracy"],rows)
    p=f"{A}/test-fresh-2-once/report.json"; rows=[]
    for task,m in (("gnn0","macro_f1"),("gnn1","auc"),("gnn2","hit_at_1")):
        q=f"models/{task}"
        rows.append([task+" "+m,val(p,q+"/support/rows"),*[val(p,q+arm+f"/metrics/{m}",q+arm+f"/ci/{m}") for arm in ("","/tuned_rf","/independent_v1_reference")]])
    o["FRESH"]=table("fresh2",["Thước đo","n","Audit khóa","RF khóa","v1 khóa"],rows)
    inventory=source(f"{I}/TRAINING_PARAMS.md")[0].read_text(encoding="utf-8")
    rows=[]
    for line in inventory.splitlines():
        if not line.startswith("| gnn") or "/audit |" not in line:
            continue
        import ast
        label,method,config,seeds,_=[x.strip() for x in line.strip("|").split("|")]
        cfg=ast.literal_eval(config[:config.rfind("}")+1])
        rows.append([label,f"{cfg['lr']:.6f}",f"{cfg['decay']:.6f}",
                     f"{cfg['hidden']}/{cfg['depth']}/{cfg['heads']}",
                     f"{cfg['dropout']:.3f}/{cfg['edge']:.3f}/{cfg['smooth']:.3f}",seeds.split("/")[-1].strip()])
    o["CFG"]=table("chosen_configs",["Audit","LR","WD","Width/depth/heads","Dropout/Edge/smooth","Tham số"],rows)
    p=f"{A}/gnn2-priors/leave-family-out.json"; rows=[]
    for mode in load(p)["comparisons"]:
        rows.append([mode,*[val(p,f"comparisons/{mode}/rf/{m}",f"comparisons/{mode}/rf_ci95/{m}") for m in ("hit_at_1","hit_at_3","mrr")]])
    rows.append(["GNN2-I v1",*[val(p,f"comparisons/random/model/{m}",f"comparisons/random/model_ci95/{m}") for m in ("hit_at_1","hit_at_3","mrr")]])
    o["PRIOR"]=table("root_priors",["Phương pháp","Hit@1","Hit@3","MRR"],rows)
    return o


def calibration():
    cal=f"{I}/calibration.json"; rows=[]
    for side in ("train-v2","validation-v2","validation-new"):
        for alpha in ("0.01","0.025"):
            q=f"gnn1/full/operating/{side}"; z=q+f"/operating/{alpha}"
            rows.append([side,val(cal,q+"/n"),alpha,val(cal,z+"/far",z+"/far_key_ci95"),val(cal,z+"/recall",z+"/recall_key_ci95")])
    o={"FAR":table("far",["Nguồn OOF","n","FAR mục tiêu","FAR thực [CI]","Recall [CI]"],rows)}
    with np.load(source(f"{I}/calibration-artifacts-v1/gnn0-probabilities.npz")[0]) as f:
        raw=f["raw_logits"]; post=f["calibrated"]
    lin=load(f"{I}/gnn0/lineage.json")
    mask=np.array([x["development_origin"]=="train-v2" for x in lin["entries"]])
    y=np.array(lin["target"])[mask]
    fig,ax=plt.subplots(1,2,figsize=(8,2.6))
    ax[0].plot([0,1],[0,1],"--",color="#777777")
    for name,p,color in (("Trước",softmax(raw[mask],axis=1),"#D55E00"),("Sau",post[mask],"#0072B2")):
        c=p.max(1); good=p.argmax(1)==y
        bins=np.minimum((c*10).astype(int),9)
        xx=[];yy=[]
        for i in sorted(set(bins)):
            take=bins==i;xx.append(c[take].mean());yy.append(good[take].mean())
        ax[0].plot(xx,yy,"o-",label=name,color=color)
    ax[0].set(xlabel="Confidence",ylabel="Accuracy trong bin",xlim=(0,1),ylim=(0,1))
    ax[0].legend(frameon=False)
    risk=load(f"{I}/calibration-artifacts-v1/risk-coverage.json")["unresolved"]
    for (name,rr),color in zip(risk.items(),["#0072B2","#D55E00","#009E73"]):
        curve=rr["risk_coverage"];ax[1].plot([x["coverage"] for x in curve],[1-x["accuracy"] for x in curve],label=name,color=color)
    ax[1].set(xlabel="Coverage",ylabel="Risk",xlim=(0,1),ylim=(0,1));ax[1].legend(frameon=False,fontsize=7)
    fig.tight_layout();save(fig,"calibration")
    o["CALFIG"]=figref("calibration","Hình 6. [D] Reliability GNN0 trên Train-v2 OOF (1.018 dòng) và risk–coverage phần abstain. Binning và đường mô tả từ điểm đã lưu, không có CI từng bin.")
    fig,axes=plt.subplots(1,3,figsize=(8,2.5))
    for task,ax in zip(("gnn0","gnn1","gnn2"),axes):
        trials=load(f"{A}/{task}-tune/selection.json")["trials"]
        ax.scatter([z["config"]["lr"] for z in trials],[z["rungs"][0]["mean"] for z in trials],s=14,color="#0072B2")
        ax.set_xscale("log");ax.set(title=task.upper(),xlabel="Learning rate",ylabel="Điểm inner screen")
    fig.tight_layout();save(fig,"sensitivity")
    o["SENS"]=figref("sensitivity","Hình 7. [D] Learning rate và điểm inner screen của 36 cấu hình mỗi tầng. Mô tả đồng biến, không có CI và không tách tác động riêng của learning rate.")
    return o


def main():
    for folder in (P,P/"figures",P/"tables"):
        folder.mkdir(exist_ok=True)
    source("FINAL")
    text=(P/"paper_template.md").read_text(encoding="utf-8")
    for k,x in {**exhibits(),**calibration()}.items():
        text=text.replace("@@"+k+"@@",x)
    text=re.sub(r"@@SRC:([^@]+)@@",lambda m:"["+source(m[1])[1]+"]",text)
    assert "@@" not in text
    rows=[[i,p,h] for p,(i,h) in SOURCES.items()]
    text+="\n\n<!-- PAGE -->\n\n## Phụ lục D. Đối chiếu artifact và SHA-256\n\n"
    text+="Bảng chỉ mục ghi đường dẫn tương đối tính từ gốc repo. Các giá trị JSON được đối chiếu trong number_ledger.csv. Số thứ tự mục, bảng, hình và định danh phiên bản là nhãn cấu trúc.\n\n"
    for ident,p,digest in rows:
        text+=f"- **{ident}** {p}  \n  SHA-256 {digest}\n"
    table("sources_sha256",["Mã","Đường dẫn","SHA-256"],rows)
    table("number_ledger",["Hiển thị","Artifact","Khóa JSON","Khóa CI"],
          [[x,p,json.dumps(k,ensure_ascii=False),json.dumps(ci,ensure_ascii=False)] for x,p,k,ci in LEDGER])
    (P/"LogRCA_paper.md").write_text(text,encoding="utf-8")


if __name__=="__main__":
    main()
