"""Verify source hashes, render figures and publish the split-v2 sprint report."""
import argparse
import hashlib
import json
import re
from datetime import datetime

import numpy as np

from split_v2_sprint_common import DATASET, ROOT, RUNS, SPLIT, SCOPE, TZ, finish, read, sha, status, write

PILOT=RUNS/"independent-review-sample-v1/model-review"
DEST=ROOT/"docs/FINAL_RESULTS_2026-12-04.md"
FIGURES=RUNS/"final-figures"
RUN_LINK="../results/gnn012-common-dkg-26-v1/runs"
LEDGER=[]


def metric(source,pointer,value,bounds=None,precision=3):
    formatted=f"{value:.{precision}f}"
    rendered=formatted+(f" [{bounds[0]:.{precision}f}–{bounds[1]:.{precision}f}]" if bounds else "")
    LEDGER.append({"source":source.relative_to(ROOT).as_posix(),"pointer":pointer,"value":value,"display":formatted})
    return rendered


def nstr(d):
    return f'{d["rows"]} / {d["keys"]} / {d["bundles"]} / {d["families"]}'


def rootstr(d):
    return f'{d["incidents"]} / {d["keys"]} / {d["bundles"]} / {d["families"]}'


def row(*p):
    return "| "+" | ".join(str(x) for x in p)+" |\n"


def table(*p):
    return row(*p)+row(*(["---"]*len(p)))


def link(run,text,file="report.json"):
    return f"[{text}]({RUN_LINK}/{run}/{file})"


def make_figures(g0,g1,g2,test,ex):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False})

    f,ax=plt.subplots(figsize=(6.2,4))
    for label,d,colour in (("Validation v2",g0["validation"],"#327a8b"),("Test-carved",test["gnn0"],"#a85d35")):
        ax.plot([r["coverage"] for r in d["coverage_accuracy_curve"]],
                [r["accuracy"] for r in d["coverage_accuracy_curve"]],"o-",label=label,color=colour)
        resolver=d["models"]["resolver"]
        ax.scatter(resolver["coverage"],resolver["conditional_accuracy"],marker="x",s=76,color=colour)
    ax.set(xlabel="Coverage",ylabel="Accuracy on covered cases",xlim=(.45,1.02),ylim=(0,1.02),title="GNN0 hybrid coverage–accuracy")
    ax.legend(frameon=False)
    f.tight_layout();f.savefig(FIGURES/"gnn0-coverage-accuracy.png",dpi=180);plt.close(f)

    c=g0["classes"]
    matrix=np.array(test["gnn0"]["models"]["model_only"]["confusion_with_abstain_last"])[:,:len(c)]
    f,ax=plt.subplots(figsize=(10,9))
    image=ax.imshow(matrix,cmap="Blues",aspect="auto")
    ax.set_xticks(range(len(c)),c,rotation=85)
    ax.set_yticks(range(len(c)),c)
    ax.set(xlabel="Predicted class",ylabel="Proxy class",title="GNN0 model-only · Test-carved counts")
    f.colorbar(image,ax=ax,shrink=.7)
    f.tight_layout();f.savefig(FIGURES/"gnn0-confusion.png",dpi=180);plt.close(f)

    f,ax=plt.subplots(figsize=(7,4))
    modes=("full","no_context","telemetry_only","nonsemantic_rf")
    for off,label,d in ((-.18,"Validation v2",{k:v["validation"] for k,v in g1["models"].items()}),
                        (.18,"Test-carved",test["gnn1"])):
        estimates=[d[k]["all"]["metrics"]["auc"] for k in modes]
        ci=np.array([d[k]["all"]["group_ci95"]["auc"] for k in modes])
        ax.errorbar(np.arange(len(modes))+off,estimates,
                    yerr=np.maximum(0,np.vstack((np.asarray(estimates)-ci[:,0],ci[:,1]-estimates))),
                    fmt="o",capsize=4,label=label)
    ax.set_xticks(range(len(modes)),("Full","No context","Telemetry only","Nonsemantic RF"))
    ax.set(ylabel="ROC-AUC with 95% group CI",ylim=(0,1.05),title="GNN1 · development proxy")
    ax.legend(frameon=False)
    f.tight_layout();f.savefig(FIGURES/"gnn1-auc.png",dpi=180);plt.close(f)

    if test["gnn2"]["all"].get("models"):
        f,ax=plt.subplots(figsize=(8,4))
        modes=list(g2["validation"]["all"]["models"])
        for off,label,d in ((-.18,"Validation v2",g2["validation"]["all"]),(.18,"Test-carved",test["gnn2"]["all"])):
            y=np.array([d["models"][m]["metrics"]["hit_at_1"] for m in modes])
            ci=np.array([d["models"][m]["group_ci95"]["hit_at_1"] for m in modes])
            ax.errorbar(np.arange(len(modes))+off,y,yerr=np.maximum(0,np.vstack((y-ci[:,0],ci[:,1]-y))),
                        fmt="o",capsize=4,label=label)
        ax.set_xticks(range(len(modes)),[m.replace("_"," ") for m in modes],rotation=20)
        ax.set(ylabel="Hit@1 with 95% group CI",ylim=(0,1.05),title="GNN2 · injected-root proxy")
        ax.legend(frameon=False)
        f.tight_layout();f.savefig(FIGURES/"gnn2-hit1.png",dpi=180);plt.close(f)

    f,ax=plt.subplots(figsize=(6.3,3))
    ax.barh(["Frozen cohort","Collection target"],[1400+ex["new_rows"],5000],color=["#327a8b","#d8dbdf"])
    ax.set_xlabel("Histories")
    ax.set_title("Expansion gate closed · no new histories")
    f.tight_layout();f.savefig(FIGURES/"expansion-counts.png",dpi=180);plt.close(f)


def protected_hashes():
    before_file=RUNS/"dec04-freeze-lineage-v1/before.json"
    before=read(before_file)
    source=read(DATASET/"shared-dataset-manifest.json")
    corpus=[DATASET/n for n in ("entity-histories.jsonl","label-review.csv","shared-dataset-manifest.json")]
    for bundle in source["source_manifests_sha256"]:
        corpus.extend(p for p in (ROOT/"results"/bundle).rglob("*") if p.is_file())
    final={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(corpus)}
    if final!=before:
        raise ValueError("Protected lineage changed")
    return final


def report_text(test_summary,g0p,g1p,g2p,mp,tp,s,ex,pilot,lineage):
    g0,g1,g2,mentor,t=[read(p) for p in (g0p,g1p,g2p,mp,tp)]
    assert all(g["status"]=="RAN" for g in (g0,g1,g2,t))
    test=t["test_carved"]
    doc="# LogRCA — kết quả đóng băng 04/12/2026\n\n"
    frozen=read(RUNS/"data-freeze-v2/manifest.json")["time"]
    doc+=f"[D] DATA FREEZE {frozen}. Hoàn tất đánh giá một lần {t['evaluated_at']} (giờ Việt Nam).\n\n"
    doc+="## Hạn chế và trung thực\n\n"
    doc+="[D] Development proxy. 0/1.400 nhãn được người duyệt độc lập. Pilot duyệt bằng rubric do mô hình lập. Test-carved được tách bằng key từ dữ liệu từng xem trong kiểm toán. Test-fresh không có; nếu thu được, nó vẫn thuộc cùng bộ sinh sandbox. Sáu lớp khó dùng chung telemetry, còn resolver đọc metadata nguồn theo luật tất định.\n\n"
    doc+=f"[D] Dữ liệu đã đóng băng với 1.400 dòng, {sum(x['keys'] for x in s['split_counts'].values())} key độc lập, {sum(x['original_groups'] for x in s['split_counts'].values())} group gốc, 36 bundle, {len(s['latest_bundle_per_family'])} họ và 26 lớp. A2 dừng vì sandbox ngắt kết nối khi ổ còn {ex['free_bytes']/1e9:.2f} GB. Số thu mới bằng 0, dưới mục tiêu 5.000 và mức sàn 3.000.\n\n"
    recheck=RUNS/"data-expansion-docker-recheck-v1/report.json"
    if recheck.exists():
        probe=read(recheck)
        if probe["kubernetes"]["code"]==0:
            doc+="[D] Docker và API kind hoạt động trở lại sau DATA FREEZE. Cohort của lần đánh giá này giữ nguyên; khả năng thu một phiên bản kế thừa được ghi ở "+link("data-expansion-docker-recheck-v1","kết quả kiểm tra lại")+".\n\n"
    doc+=table("Tập","Dòng / key / bundle / họ","Lớp","Nguồn")
    for name,d in s["split_counts"].items():
        doc+=row("[D] "+name,nstr(d),len(d["classes"]),link("split-v2","manifest","split-manifest.json"))
    doc+=f"\n[D] 0 key chéo tập. Test-carved chia sẻ {len(s['test_bundles_shared_with_other_splits'])}/{len(s['test_bundles'])} bundle với tập khác, nên Test-carved không phải holdout nguyên bundle. "
    doc+=f"Pilot: {pilot['all']['decided']}/{pilot['all']['n']} quyết định, {pilot['all']['unclear_fraction']:.1%} unclear và {pilot['unseen_key_root']['root_identified']}/24 root xác định được. "
    doc+="Xem "+link("independent-review-sample-v1/model-review","báo cáo pilot","REPORT.md")+".\n\n"
    doc+="## GNN0 · model-only, resolver và hybrid\n\n"
    doc+=table("Tập / phương pháp","Dòng / key / bundle / họ","Coverage","Accuracy phần phủ [CI group 95%]","Accuracy toàn tập")
    for split,d,src,prefix in (("Train key-CV",g0["train_cv"],g0p,["train_cv"]),("Validation v2",g0["validation"],g0p,["validation"]),
                               ("Test-carved",test["gnn0"],tp,["test_carved","gnn0"])):
        for name in ("model_only","resolver","hybrid"):
            z=d["models"][name]
            path=prefix+["models",name]
            doc+=row(f"[D] {split} / {name}",nstr(d["counts"]),metric(src,path+["coverage"],z["coverage"]),
                     metric(src,path+["conditional_accuracy"],z["conditional_accuracy"],z["group_ci95"]["conditional_accuracy"]),
                     metric(src,path+["all_row_accuracy"],z["all_row_accuracy"]))
    doc+=f"\n[D] 3 seed 1305–1307. Resolver kind và API tính riêng trong {link('split-v2-gnn0-v1','báo cáo GNN0')}. Pod-path/fragment abstain, sau đó fallback MLP có ngưỡng 0,35 đã định trước; temperature fit trên Train OOF.\n\n"
    for split,d,src,prefix in (("Validation v2",g0["validation"],g0p,["validation"]),
                               ("Test-carved",test["gnn0"],tp,["test_carved","gnn0"])):
        a=d.get("model_on_unresolved")
        if a:
            score_uncovered=metric(src,prefix+["model_on_unresolved","conditional_accuracy"],
                                   a["conditional_accuracy"],a["group_ci95"]["conditional_accuracy"])
            doc+=f"- [D] {split}: resolver abstain {d['fallback_rows']} dòng. Model-only trên phần này có accuracy {score_uncovered}; hybrid chấp nhận {d['fallback_routed']} dự đoán ở ngưỡng đã khóa.\n"
    doc+="\n"
    doc+=table("Train holdout","Mô hình","Accuracy toàn mẫu [CI group 95%]","Accuracy lớp thấy trong fit")
    for proto,item in g0["cv"].items():
        for model,d in item.items():
            a,b=d["all"],d["classes_seen"]
            doc+=row(f"[D] {proto}",model,
             metric(g0p,["cv",proto,model,"all","conditional_accuracy"],a["conditional_accuracy"],a["group_ci95"]["conditional_accuracy"]),
             metric(g0p,["cv",proto,model,"classes_seen","conditional_accuracy"],b["conditional_accuracy"],b["group_ci95"]["conditional_accuracy"]))
    hard=sum(g0["hard_evidence"]["indistinguishable_rows_by_class"].values())
    held_hard=sum(test["gnn0"]["hard_evidence"]["indistinguishable_rows_by_class"].values())
    doc+=f"\n[D] {hard+held_hard} lịch sử của sáu lớp có telemetry trùng khác lớp trong cùng group và không có nút/cạnh đích trong snapshot ({hard} Train/Validation, {held_hard} Test-carved). Các chỉ số per-class và confusion nằm trong JSON. Group-mean dùng các dòng khác của key hoàn chỉnh; đây là phép chẩn đoán hồi cứu. [G] Neighbor có thể phản ánh fingerprint kịch bản; dùng chênh lệch key/family để kiểm tra thay vì suy luận nhân quả.\n\n"
    doc+="## GNN1 · normal/fault/uncertain\n\n"
    doc+=table("Split / mô hình","Dòng / key / bundle / họ","AP [CI group]","AUC [CI group]","Recall @1% / @2,5%","FAR thực","Coverage 3-state")
    for split,src,models in (("Validation v2",g1p,{k:(v["validation"],["models",k,"validation"]) for k,v in g1["models"].items()}),
                             ("Test-carved",tp,{k:(v,["test_carved","gnn1",k]) for k,v in test["gnn1"].items()})):
        for name,(slices,path) in models.items():
            q=slices["all"]; v=q["metrics"]; ci=q["group_ci95"]; z=path+["all","metrics"]
            doc+=row(f"[D] {split} / {name}",nstr(q["counts"]),metric(src,z+["ap"],v["ap"],ci["ap"]),
                    metric(src,z+["auc"],v["auc"],ci["auc"]),
                    " / ".join(metric(src,z+[k],v[k]) for k in ("recall_1pct","recall_2_5pct")),
                    " / ".join(metric(src,z+[k],v[k]) for k in ("far_1pct","far_2_5pct")),
                    metric(src,path+["all","three_state","coverage"],q["three_state"]["coverage"]))
    doc+="\n[D] Ba seed. Early stopping, temperature và ngưỡng FAR dùng Train grouped OOF. Baseline RF dùng cutoff gap, count và tóm tắt giá trị, bỏ khoảng prediction_time–cutoff có thể gắn witness. Các lát cắt context, FN, loss theo epoch và accuracy khi quyết định: "+link("split-v2-gnn1-v1","JSON GNN1")+". [G] Tổng quát hóa sang anomaly thật cần nhãn duyệt độc lập và dữ liệu ngoài harness.\n\n"
    paired_path=RUNS/"split-v2-paired-audit-v1/report.json"
    if paired_path.exists():
        p=read(paired_path)["gnn1_telemetry_minus_rf"]["validation"]
        ma=metric(paired_path,["gnn1_telemetry_minus_rf","validation","delta_auc_ap",0],
                  p["delta_auc_ap"][0],p["paired_key_ci95"][0])
        lo,hi=p["paired_key_ci95"][0]
        judgement="cao hơn RF trên Validation v2" if lo>0 else "thấp hơn RF trên Validation v2" if hi<0 else "chưa phân biệt được với RF trên Validation v2"
        doc+=f"[D] ΔAUC ghép cặp (telemetry − RF) {ma} theo bootstrap key. Telemetry {judgement}. "+link("split-v2-paired-audit-v1","Đối chiếu ghép cặp và per-class")+"\n\n"
    doc+="## GNN2 · root ranking\n\n"
    doc+=table("Split / phương pháp","Incident / key / bundle / họ","Hit@1 [CI group]","Hit@3 [CI group]","MRR [CI group]")
    for split,src,d,prefix in (("Validation v2",g2p,g2["validation"],["validation"]),
                               ("Test-carved",tp,test["gnn2"],["test_carved","gnn2"])):
        q=d["all"]
        if "models" not in q:
            doc+=row("[D] "+split,"0","chưa kết luận","—","—")
            continue
        for name,m in q["models"].items():
            p=prefix+["all","models",name,"metrics"]
            doc+=row(f"[D] {split} / {name}",rootstr(q),*[metric(src,p+[k],m["metrics"][k],m["group_ci95"][k])
                                                        for k in ("hit_at_1","hit_at_3","mrr")])
    z=g2["validation"]["all"]
    doc+=f"\n[D] Validation có {z['root_classes']} lớp root và trung bình {z['mean_candidates']:.2f} candidate/incident. Key v2 giữa Train và Validation/Test tách tuyệt đối, nên lát cắt v2 key-seen rỗng. Lát cắt theo khóa lịch sử vẫn được giữ riêng trong {link('split-v2-gnn2-v1','JSON GNN2')}. [G] Khoảng cách tới triệu chứng proxy chưa xác lập nguyên nhân thật.\n\n"
    doc+="## Phương pháp của thầy (P0–P3)\n\n"
    doc+=table("Phương pháp","Trạng thái","Giải thích")
    for name,state in mentor["statuses"].items():
        doc+=row("[D] "+name,state,mentor["reasons"].get(name,"Kết quả trong bảng matched Validation."))
    doc+="\n"+table("Cấu hình / head","Một số đo matched Validation [CI group]","n")
    for name,heads in mentor["validation"].items():
        for task,values in heads.items():
            k="auc" if task=="fault" else "hit_at_1"
            doc+=row(f"[D] {name} / {task}",metric(mp,["validation",name,task,"metrics",k],values["metrics"][k],values["group_ci95"][k]),
                     mentor["sample_sizes"][task+"_validation"])
    for name,heads in test["p3"].items():
        for task,values in heads.items():
            k="auc" if task=="fault" else "hit_at_1"
            n=test["counts"]["rows"] if task=="fault" else test["gnn2"]["all"]["incidents"]
            doc+=row(f"[D] Test-carved / P3-{name} / {task}",metric(tp,["test_carved","p3",name,task,"metrics",k],
                                                                 values["metrics"][k],values["group_ci95"][k]),n)
    doc+=f"\n[D] Width thực tế fault/root = {mentor['configuration']['fault_width']}/{mentor['configuration']['root_width']}. Cùng Train OOF/Validation, ba seed. Không gộp tầng hoặc ước lượng cổng end-to-end; chi tiết ở {link('mentor-protocol-p0-p3-v1','báo cáo mentor','REPORT.md')}.\n\n"
    doc+="## Chênh lệch giao thức so với hướng dẫn của thầy\n\n"
    doc+="- [D] Split v2 kế thừa bất biến. Hướng dẫn trước giữ split lịch sử và không mở Test. Sprint này gom key trùng, tạo Test-carved và chỉ đọc một lần sau khóa cấu hình.\n"
    doc+="- [D] Thu mới bằng 0 do cổng sandbox. Không đo tác động mở rộng, không có Test-fresh.\n"
    doc+="- [D] Resolver source kind/API có tách báo cáo; hybrid dùng luật trước rồi fallback; pipeline so sánh các head theo target và mẫu số riêng.\n\n"
    doc+="## Trạng thái còn mở và kiểm tra\n\n"
    doc+=f"- [D] Pytest: {test_summary}.\n"
    doc+="- [D] BLOCKED: mở rộng dữ liệu, Test-fresh, GNN3. NOT RUN: P2 joint fine-tune. NOT APPLICABLE: cộng logit khác task P1. NOT ESTIMABLE: cổng >88% end-to-end trên benchmark độc lập.\n"
    doc+="- [D] SHA-256 khớp trước/sau cho "+str(len(lineage))+" tệp gồm toàn bộ 36 bundle và ba tệp cha.\n"
    doc+="\n"+link("final-test-v1","Đánh giá một lần")+" · "+link("final-figures","Hình và đối chiếu số liệu","manifest.json")+".\n"
    return doc


def check_numbers(text):
    for entry in LEDGER:
        value=read(ROOT/entry["source"])
        for step in entry["pointer"]:
            value=value[step]
        if value!=entry["value"] or entry["display"] not in text:
            raise ValueError(f"Rendered metric differs from source: {entry}")


def update_root_docs():
    p=ROOT/"README.md"
    source=p.read_bytes().decode("utf-8")
    nl="\r\n" if "\r\n" in source else "\n"
    old_start=source.index("## Research scope")
    old_end=source.index("## Current implementation")
    decisions_path=ROOT/"DECISIONS.md"
    if re.search(rb"(?m)^37\. ",decisions_path.read_bytes()):
        raise ValueError("Decision numbering already contains #37")
    overview="""## Current research scope

The active sprint uses the 26-class DKG sandbox cohort (Host excluded) and the GNN0 → DKG → GNN1 → GNN2 path. The immutable split v2 has 1,018 Train, 255 Validation, and 127 carved Test histories, partitioned by normalized group key. Labels are development proxies, with zero independent human adjudications. The carved Test contains previously audited histories. The sandbox collection gate yielded zero fresh histories.

Resolver-only, learned GNN0, and hybrid scores are reported separately. GNN1 scores fault detection and GNN2 scores candidate ranking on their respective denominators. GNN3 is outside this sprint. See the [final report](docs/FINAL_RESULTS_2026-12-04.md), [split manifest](results/gnn012-common-dkg-26-v1/runs/split-v2/split-manifest.json), and [mentor protocol results](results/gnn012-common-dkg-26-v1/runs/mentor-protocol-p0-p3-v1/REPORT.md). The historical Unified data and commands below belong to separate cohorts.

## Historical datasets and implementation

"""
    updated=source[:old_start]+overview.replace("\n",nl)+source[old_end+len("## Current implementation")+len(nl)*2:]
    p.write_bytes(updated.encode("utf-8"))
    decisions="""
37. Keep split v2 as an immutable child of the 26-class DKG sandbox cohort. Atomize normalized group keys and keep historical splits unchanged. Carved Test is a single locked evaluation on previously audited examples.
38. Stop fresh collection when the local sandbox fails the collection gate. Freeze the original 1,400 histories and record zero new histories and zero fresh Test examples.
39. Separate exact source-kind and API-path resolution from the learned GNN0. Abstain on ambiguous Pod paths or conflicting rules; use a calibrated fallback with its own abstention threshold.
40. Retain the blinded model-review pilot as an evidence diagnostic. Keep reviewer verdicts immutable after unblinding and keep human adjudication at zero.
41. Report each target separately. Cross-task weighted-logit addition is not applicable; supervised GNN3 and the end-to-end 88% claim remain out of estimator scope. Preserve P0, Sequential and P3 comparisons on matched proxy cases.
"""
    with decisions_path.open("ab") as f:
        f.write(decisions.encode("utf-8"))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--test-summary",required=True)
    args=cli.parse_args()
    if DEST.exists() or FIGURES.exists():
        raise FileExistsError("Packaging has already started")
    g0p,g1p,g2p,mp,tp=[RUNS/n/"report.json" for n in (
        "split-v2-gnn0-v1","split-v2-gnn1-v1","split-v2-gnn2-v1","mentor-protocol-p0-p3-v1","final-test-v1")]
    split=read(SPLIT/"split-manifest.json")
    expansion=read(RUNS/"data-expansion-v2/manifest.json")
    lineage=protected_hashes()
    text=report_text(args.test_summary,g0p,g1p,g2p,mp,tp,split,expansion,read(PILOT/"report.json"),lineage)
    check_numbers(text)
    FIGURES.mkdir()
    make_figures(read(g0p),read(g1p),read(g2p),read(tp)["test_carved"],expansion)
    with DEST.open("x",encoding="utf-8") as f:
        f.write(text)
    update_root_docs()
    write(FIGURES/"lineage-sha256-after.json",lineage)
    write(FIGURES/"verification.json",{"status":"PASS","metrics_verified":len(LEDGER),"entries":LEDGER,
          "final_report_sha256":sha(DEST)})
    finish(FIGURES)
    status(f"E RAN · đối chiếu {len(LEDGER)} số với JSON; SHA-256 {len(lineage)} tệp khớp; FINAL_RESULTS và hình đã lưu.")


if __name__=="__main__":
    main()
