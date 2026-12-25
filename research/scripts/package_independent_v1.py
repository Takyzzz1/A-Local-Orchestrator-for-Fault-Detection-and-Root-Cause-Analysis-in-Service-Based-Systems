"""Publish one coherent independent-study report from immutable task JSON artifacts."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np

from independent_v1_data import OUT, disk_guard
from split_v2_sprint_common import ROOT, RUNS, TZ, finish, read, sha, status, write

LINK="../results/gnn012-common-dkg-26-v1/runs/independent-v1"
PACKAGE=OUT/"package"
LEDGER=[]


def row(*values):
    return "| "+" | ".join(map(str,values))+" |\n"


def table(*values):
    return row(*values)+row(*(["---"]*len(values)))


def get(path,keys):
    result=read(path)
    for k in keys:
        result=result[k]
    return result


def value(path,keys,ci=None):
    x=get(path,keys)
    if x is None:
        return "chưa kết luận"
    result=f"{x:.3f}"
    LEDGER.append((path.relative_to(ROOT).as_posix(),keys,x,result))
    if ci:
        bounds=get(path,ci[:-1]).get(ci[-1])
        if bounds is None:
            return result+" [CI chưa ước lượng được]"
        b=f"[{bounds[0]:.3f}–{bounds[1]:.3f}]"
        LEDGER.append((path.relative_to(ROOT).as_posix(),ci,bounds,b))
        result+=" "+b
    return result


def logline(path,keys,text):
    LEDGER.append((path.relative_to(ROOT).as_posix(),keys,get(path,keys),text))


def check(text):
    for path,keys,x,display in LEDGER:
        if get(ROOT/path,keys)!=x or display not in text:
            raise ValueError(f"Report number mismatch: {path} {keys}")


def n(d):
    parts=("rows","groups" if "groups" in d else "original_groups","keys","bundles","families")
    return " / ".join(str(d[k]) for k in parts)


def protected():
    before=read(RUNS/"dec04-freeze-lineage-v1/before.json")
    after={p:sha(ROOT/p) for p in before}
    if after!=before:
        raise ValueError("Protected source lineage hash changed")
    return after


def combine_dkg(development,test):
    s=defaultdict(Counter)
    all_counts=Counter()
    for table in (development,*test):
        all_counts.update(table["edge_counts"])
        for cls,numbers in table["per_class"].items():
            s[cls].update(numbers)
    return {"total":dict(all_counts),"classes":{c:dict(k) for c,k in sorted(s.items())}}


def figures(reports,calibration):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    baseline={"gnn0":("gatv2","macro_f1"),"gnn1":("full","ap"),"gnn2":("gatv2","mrr")}
    fig,axes=plt.subplots(1,3,figsize=(10,3.6))
    for ax,(task,report) in zip(axes,reports.items(),strict=True):
        target,metric=baseline[task]
        protocols=("key-repeat-1","key-repeat-2","key-repeat-3","leave-family-out")
        for mode,style in (("model","o-"),("rf","s--")):
            yy=[]; ci=[]
            for k in protocols:
                r=report["comparisons"][k]["results"][target]
                yy.append(r[mode][metric]); ci.append(r[mode+"_ci95"][metric])
            y=np.asarray(yy);ci=np.asarray(ci)
            ax.errorbar(range(4),y,yerr=np.maximum(0,np.vstack((y-ci[:,0],ci[:,1]-y))),fmt=style,capsize=3,label=mode)
        ax.set_xticks(range(4),["Key 1","Key 2","Key 3","LOFO"])
        ax.set(ylim=(0,1.02),title=f"{task.upper()} · {metric}")
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(PACKAGE/"nested-oof-across-tasks.png",dpi=170)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,4))
    for mode,curve in read(OUT/"calibration-artifacts-v1/risk-coverage.json")["unresolved"].items():
        ax.plot([r["coverage"] for r in curve["risk_coverage"]],
                [1-r["accuracy"] for r in curve["risk_coverage"]],label=mode)
    ax.set(title="GNN0-I unresolved · Train OOF",xlabel="Coverage",ylabel="Risk",xlim=(0,1),ylim=(0,1))
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(PACKAGE/"gnn0-risk-coverage.png",dpi=170)
    plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(11,6))
    for column,(task,(_,metric)) in enumerate(baseline.items()):
        trials=sorted(read(OUT/task/"diagnostics.json")["learning_curve"].values(),
                      key=lambda trial:trial["fit_rows"])
        ax=axes[0,column]
        ax.plot([trial["fit_rows"] for trial in trials],
                [trial["held"][metric] for trial in trials],"o-")
        ax.set(title=task.upper(),xlabel="Training rows",ylabel=f"Held {metric}")
        ax=axes[1,column]
        curve=trials[-1]["curve"]
        for key,label in (("fit_loss","Train loss"),("inner_nll","Held NLL")):
            ax.plot([point["epoch"] for point in curve],
                    [point[key] for point in curve],label=label)
        ax.set(xlabel="Epoch",ylabel="Loss")
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(PACKAGE/"learning-diagnostics.png",dpi=170)
    plt.close(fig)


def generate(test_summary):
    reports={k:read(OUT/k/"report.json") for k in ("gnn0","gnn1","gnn2")}
    cal_path=OUT/"calibration.json"
    cal=read(cal_path)
    fm=read(OUT/"fusion/report.json")
    paths={k:OUT/"test-second-look"/f"{k}.json" for k in ("test-carved","test-fresh")}
    second={k:read(v) for k,v in paths.items()}
    dkg=combine_dkg(read(OUT/"dkg-development.json"),[j["dkg"] for j in second.values() if "dkg" in j])
    labels=read(OUT/"fault-type-support.json")
    t="# LogRCA · đánh giá độc lập v1 trên cohort DKG 26 lớp\n\n"
    t+="## Hạn chế và trung thực\n\n[D] Development proxy; **0 nhãn được người duyệt độc lập**. Tổng kho 2.065 dòng gồm 1.508 dòng vùng phát triển và hai tập Test đã xem trước. Số chính là CV lồng theo key/họ. Lượt Test của cấu hình độc lập là **đã xem lần hai, chỉ tham khảo**. Test-fresh dùng cùng bộ sinh sandbox; Test-carved có bundle giao nhau với phát triển. Sáu lớp có telemetry dùng chung. Resolver là luật đọc evidence, không phải mô hình học. GNN3 bị chặn, cổng end-to-end >88% chưa ước lượng được.\n\n"
    t+="[D] Giữ bản gốc trước sửa ở [pre-independent-snapshot](../results/gnn012-common-dkg-26-v1/runs/pre-independent-snapshot/FINAL_RESULTS_2026-12-04.md). Bản này chỉ dùng cohort DKG; nhật ký V8 là thí nghiệm khác. A2 trước từng dừng vì sandbox/đĩa; lượt sau đã cố định 665 dòng mới, gồm 235 Validation-mới và 430 Test-fresh.\n\n"
    t+="## Thông số train từng mô hình\n\nCheckpoint trước đây: [TRAINING_PARAMS.md]("+LINK+"/TRAINING_PARAMS.md). Tất cả model độc lập dùng AdamW, gradient clip 1,0, năm seed refit, scaler fit theo fold và chọn epoch bằng inner watch. GNN0/GNN2 dùng attention hai hoặc bốn head và DropEdge. GNN1 dùng GRU; các nhánh full/no_context/telemetry_only giữ cửa sổ ba bước.\n\n"
    t+=table("Tầng","Đã thử / shortlist","Cấu hình chốt","Epoch","Số tham số một seed")
    import torch
    for task,rep in reports.items():
        p=OUT/task/"report.json"
        conf=rep["final_selection"]
        cfg=conf["config"]
        state=torch.load(OUT/task/"checkpoint.pt",weights_only=True)["models"]
        number=sum(v.numel() for v in next(iter(state.values()))["weights"][0].values())
        t+=row(task,f"{rep['budget']['actual_trials_per_outer']} / {rep['budget']['actual_shortlist']}",
               f"lr={cfg['lr']:.5f}; wd={cfg['decay']:.5f}; width={cfg['hidden']}; depth={cfg['depth']}; heads={cfg['heads']}; dropout={cfg['dropout']:.3f}; DropEdge={cfg['edge']:.3f}; smoothing={cfg['smooth']:.3f}",
               conf["epoch"],number)
    t+="\n[D] Giảm độ rộng random search theo phép đo CPU, vẫn giữ 3 repeat × 3 outer key folds, 3 inner folds, exact leave-family-out và năm seed refit. Quy tắc 1 SE áp dụng trong shortlist. Shortlist một ứng viên không đo được đánh đổi độ đơn giản giữa các ứng viên xác nhận. Với ngân sách này chỉ chạy một vòng sàng lọc và xác nhận mỗi fold, nên chưa thực hiện quy tắc dừng sau hai vòng liên tiếp không cải thiện. Folder từng tầng lưu phân bố, loss/epoch, đường học theo số mẫu, xáo nhãn và overfit một batch. Xáo nhãn trong key thuần lớp giữ nguyên tương quan giữa key và lớp, nên chưa đủ để loại shortcut.\n\n"
    t+="## Độc lập hay không (bảng phụ thuộc trước và sau)\n\n"+table("Tầng","Trước","Sau")
    t+=row("GNN0","Telemetry/spec; hybrid ngoài mô hình","Telemetry đích và cạnh hợp lệ; resolver chỉ dùng ở nhánh báo cáo/hybrid")
    t+=row("GNN1","Không dùng GNN0","Vẫn không dùng GNN0, kind, locator hoặc pha; đo ba biến thể context")
    t+=row("GNN2 P0","GNN1 OOF + DKG","Ranker độc lập dùng z-score, bậc, khoảng cách và telemetry candidate; không dùng detector")
    t+=row("P2/P3/Sequential","Có phụ thuộc tầng","So sánh có phụ thuộc, ghi riêng với P0")
    t+="\n## DKG và nhãn loại lỗi\n\n"
    e=dkg["total"]
    t+=f"[D] Kiểm tra được {e['rows']} dòng, {e['touching']} dòng có cạnh hợp lệ chạm thực thể đích ({e['touching']/e['rows']:.1%}). Snapshot theo group, split và cutoff; chỉ giữ cặp endpoint quan sát được và cạnh có available_at trước cutoff. Tầng GATv2 được đối chiếu MLP trên cùng fold; lớp thiếu cạnh chưa đo được lợi ích message passing.\n\n"
    t+=table("Lớp","Dòng","Có cạnh chạm đích")
    for name,part in dkg["classes"].items():
        t+=row(name,part["rows"],part.get("touching",0))
    t+=f"\n[D] Có {len(labels['eligible'])}/{len(labels['cells'])} ô lớp × loại lỗi đạt điều kiện 20 Train / 10 Validation key. Chỉ có một loại đủ hỗ trợ nên mô hình fault giữ nhị phân. Metadata loại lỗi chỉ dùng phía nhãn. [Kiểm tra hỗ trợ]({LINK}/fault-type-support.json)\n\n"
    t+="## Kết quả chính · CV lồng, development proxy\n\n"
    t+=table("Tầng / biến thể / giao thức","Dòng hoặc incident / group / key / bundle / họ","Thước đo","Model [CI 95% key]","RF [CI 95% key]")
    primary={"gnn0":("accuracy","macro_f1"),"gnn1":("ap","auc"),"gnn2":("hit_at_1","hit_at_3","mrr")}
    for task,r in reports.items():
        p=OUT/task/"report.json"
        for protocol,part in r["comparisons"].items():
            for mode in part["results"]:
                for k in primary[task]:
                    q=["comparisons",protocol,"results",mode]
                    t+=row(f"[D] {task}/{mode}/{protocol}",n(part["support"]),k,
                           value(p,q+["model",k],q+["model_ci95",k]),value(p,q+["rf",k],q+["rf_ci95",k]))
    t+=f"\nCI ghép cặp model − RF, điểm từng seed và SD lưu trong report.json từng tầng. Validation-v2/mới là lát cắt OOF theo nguồn phát triển, ghi một lượt trong validation-looks.csv. Xem [CV lồng]({LINK}/package/nested-oof-across-tasks.png) và [đường học theo số mẫu và epoch]({LINK}/package/learning-diagnostics.png).\n\n"
    t+="## Siêu tham số đã chọn và ngưỡng\n\n"
    g0=cal["gnn0"]
    t+=f"[D] GNN0-I: T={g0['temperature']:.3f}; ECE Train-OOF {g0['ece_before']:.3f} → {g0['ece_after']:.3f}; T cũ {g0['old_temperature_investigation']['old_T']:.3f}. T cũ lớn cho thấy logit quá sắc so với tỷ lệ đúng; chưa tách được ảnh hưởng scaling, decay và số epoch. Chọn confidence theo AURC ({cal['chosen_gnn0_fallback']}); fallback {'abstain toàn bộ' if g0['fallback'] is None else 'lấy ngưỡng đã khóa'} khi xét cận dưới exact theo key ≥0,80. Resolver tách riêng, coverage và exact CI đọc từ calibration.json.\n\n"
    t+=table("Nguồn OOF","Dòng / group / key / bundle / họ","Model-only / trên phần resolver abstain","Resolver phủ / đúng [CI exact theo key]","Hybrid phủ / đúng trên toàn tập")
    for side in ("train-v2","validation-v2","validation-new"):
        block=g0[side]
        q=["gnn0",side]
        t+=row(side,n(cal["support"][side]),
               " / ".join(value(cal_path,q+[k]) for k in ("model_only_accuracy","model_only_on_abstain")),
               f'{block["resolver_rows"]/block["n"]:.3f} / '+
               value(cal_path,q+["resolver_accuracy"],q+["resolver_exact_ci_by_all_correct_keys"]),
               " / ".join(value(cal_path,q+[k]) for k in ("hybrid_coverage","hybrid_accuracy_abstain_wrong")))
    t+=f"\nCI resolver dùng tỷ lệ key đúng toàn bộ. Xem [risk–coverage trên Train OOF]({LINK}/package/gnn0-risk-coverage.png).\n\n"
    t+="[D] Kiểm tra Train/Validation-v2 cho thấy resolver mất độ phủ khi nguồn thiếu kind chính xác và API path phân biệt được đích. Một số lớp dùng chung telemetry thường rơi vào nhóm này. Đây là cơ chế phù hợp với mức giảm độ phủ ở bundle mới. Dữ liệu v2 chưa đủ để quy toàn bộ chênh lệch cho một nguyên nhân.\n\n"
    t+=table("GNN1 / nguồn OOF","Dòng / group / key / bundle / họ","Mục tiêu FAR","Ngưỡng","Recall [CI 95% key]","FAR [CI 95% key]","Phủ quyết định / accuracy phần phủ")
    for mode,d in cal["gnn1"].items():
        for side,r in d["operating"].items():
            q=["gnn1",mode,"operating",side]
            for alpha,threshold in zip(("0.01","0.025"),d["thresholds"],strict=True):
                k=q+["operating",alpha]
                t+=row(f"{mode} / {side}",n(cal["support"][side]),f"{float(alpha):.1%}",f"{threshold:.4f}",
                       value(cal_path,k+["recall"],k+["recall_key_ci95"]),
                       value(cal_path,k+["far"],k+["far_key_ci95"]),
                       " / ".join(value(cal_path,q+[name]) for name in ("coverage","conditional_accuracy")))
    t+="\nNgưỡng conformal lấy các điểm âm từ OOF Train-v2 và báo độ dao động theo fold và repeat. Các dòng cùng key có thể phụ thuộc nhau, nên phải đọc FAR quan sát và CI theo key khi chuyển sang bundle khác. Chi phí minh họa là 0,5 cho uncertain, 1 cho false alarm và 5 cho miss.\n\n"
    t+="## Phương pháp của thầy P0–P3\n\n"
    t+=table("Phương pháp","Trạng thái","n entity / incident dùng để fit")
    for method,state in fm["methods"].items():
        if state=="RAN":
            entity,root=("aligned_entity","aligned_root") if method=="P0" else ("train_fusion_entity","train_fusion_root")
            support=f"{fm['counts'][entity]} / {fm['counts'][root]}"
        else:
            support="—"
        t+=row(method,state,support)
    t+=f"\n[D] P2 khóa backbone P0, mở task head và adapter chia sẻ, dùng λ={fm['selected_lambda']} chọn bằng Train-v2 grouped CV trên proxy OOF. P3 width 27 cho entity/fault và 28 mỗi candidate qua anchor chính xác; CNN và Dense đối chiếu. Sequential là một comparator anchor duy nhất. Chi tiết kiến trúc và khởi tạo ở [report]({LINK}/fusion/report.json).\n\n"
    t+="## Test đã xem lần hai · chỉ tham khảo\n\n"
    t+=table("Tập / tầng / mô hình","Dòng hoặc incident / group / key / bundle / họ","Thước đo","Giá trị [CI key 95%]","Đối chiếu [CI key 95%]")
    for side,p in paths.items():
        r=second[side]
        if r.get("status")=="BLOCKED":
            t+=row(side,"—","chưa kết luận",r.get("reason"),"—")
            continue
        for task, modes in r["models"].items():
            for mode,x in modes.items():
                for k in primary[task]:
                    q=["models",task,mode]
                    t+=row(f"[D] {side}/{task}/{mode}",n(x["support"]),k,
                           value(p,q+["model",k],q+["model_ci95",k]),
                           "RF "+value(p,q+["rf",k],q+["rf_ci95",k]))
        for mode,targets in r["fusion"].items():
            for task,x in targets.items():
                k=primary[task][-1]; q=["fusion",mode,task]
                t+=row(f"[D] {side}/{mode}/{task}",n(x["support"]),k,
                       value(p,q+["model",k],q+["model_ci95",k]),
                       "P0 "+value(p,q+["rf",k],q+["rf_ci95",k]))
        t+="\n"
    t+=table("Test xem lần hai / GNN0","Dòng / group / key / bundle / họ","Model-only trên phần resolver abstain","Resolver phủ / đúng [CI exact theo key]","Hybrid phủ / đúng toàn tập [CI 95% key]")
    for side,p in paths.items():
        if second[side].get("status")=="BLOCKED":
            continue
        q=["hybrid"]
        t+=row(f"[D] {side}",n(second[side]["models"]["gnn0"]["gatv2"]["support"]),
               value(p,q+["model_only_on_resolver_abstain"]),
               value(p,q+["resolver_coverage"])+" / "+value(p,q+["resolver_accuracy"],q+["resolver_ci_exact_all_correct_keys"]),
               value(p,q+["hybrid_coverage"])+" / "+value(p,q+["hybrid_accuracy_abstain_wrong"],q+["hybrid_accuracy_group_ci"]))
    t+="\n"
    t+=table("Test xem lần hai / GNN1","Dòng / group / key / bundle / họ","Mục tiêu FAR","Recall [CI 95% key]","FAR thực [CI 95% key]")
    for side,p in paths.items():
        r=second[side]
        if r.get("status")=="BLOCKED":
            continue
        for mode in ("full","no_context","telemetry_only","rf"):
            q=(["gnn1_rf_operating"] if mode=="rf" else ["models","gnn1",mode,"far"])+["all"]
            if "metrics" not in get(p,q):
                continue
            for target,suffix in (("1%","1pct"),("2,5%","2_5pct")):
                t+=row(f"[D] {side}/{mode}",n(get(p,q+["counts"])),target,
                       value(p,q+["metrics","recall_"+suffix],q+["group_ci95","recall_"+suffix]),
                       value(p,q+["metrics","far_"+suffix],q+["group_ci95","far_"+suffix]))
    t+="\n[D] Phần resolver/coverage và các đối chiếu ngữ cảnh nằm trong JSON Test. So sánh P2–P0 dùng CI ghép cặp theo key. Kiến trúc và ngưỡng được khóa trước khi chấm. Test-fresh-2 tùy chọn ghi NOT RUN để dành tài nguyên và dung lượng cho CV lồng.\n\n"
    t+="## Phát hiện và hạn chế\n\n"
    g0_path=OUT/"gnn0/report.json"
    def g0_macro(protocol):
        q=["comparisons",protocol,"results","gatv2"]
        return value(g0_path,q+["model","macro_f1"],q+["model_ci95","macro_f1"])
    t+="[D] Macro-F1 GNN0-I theo key là "+", ".join(g0_macro(f"key-repeat-{i}") for i in (1,2,3))
    t+=". Khi giữ nguyên một họ ngoài tập fit, macro-F1 giảm xuống "+g0_macro("leave-family-out")+".\n\n"
    p=OUT/"gnn1/report.json"
    q=["comparisons","leave-family-out","results"]
    t+="[D] GNN1 tách theo họ, AUC [CI 95% key] "
    t+=", ".join(f"{label} "+value(p,q+[mode,"model","auc"],q+[mode,"model_ci95","auc"])
                  for mode,label in (("full","full"),("no_context","no_context"),("telemetry_only","telemetry_only")))
    t+=", RF phi ngữ nghĩa "+value(p,q+["full","rf","auc"],q+["full","rf_ci95","auc"])+".\n\n"
    for task,k in (("gnn0","macro_f1"),("gnn1","ap"),("gnn2","mrr")):
        p=OUT/task/"report.json"
        mode=("full" if task=="gnn1" else "gatv2")
        q=["comparisons","leave-family-out","results",mode,"paired_model_minus_rf_ci95",k]
        lo,hi=get(p,q)
        verdict="CI chứa 0, chưa kết luận vượt RF" if lo<=0<=hi else "CI nằm trên 0" if lo>0 else "CI nằm dưới 0"
        t+=f"- [D] {task.upper()} leave-family-out, Δ {k} model − RF: CI [{lo:.3f}–{hi:.3f}]; {verdict}.\n"
    t+="\n[G] Nguồn thu, lịch dựng kịch bản và mẫu thiếu telemetry có thể ảnh hưởng đến khả năng tổng quát hóa. Kênh probe định tuyến theo nguồn có thể làm lộ loại đối tượng qua mẫu thiếu dù tensor không chứa nhãn lớp. Tỷ lệ có cạnh chạm đích đo độ phủ cấu trúc. Ước lượng chính đến từ OOF nhóm/họ, với hai Test đã xem lần hai để tham khảo.\n"
    t+=f"\n[D] Pytest: {test_summary}. Đối chiếu số tự động và SHA-256: [manifest]({LINK}/package/manifest.json).\n"
    return t,reports,cal,dkg


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pytest",required=True)
    args=parser.parse_args()
    disk_guard()
    if PACKAGE.exists():
        raise FileExistsError(PACKAGE)
    hashes=protected()
    text,reports,cal,dkg=generate(args.pytest)
    check(text)
    PACKAGE.mkdir()
    figures(reports,cal)
    report=ROOT/"docs/FINAL_RESULTS_2026-12-04.md"
    report.write_text(text,encoding="utf-8")
    p=ROOT/"README.md"
    raw=p.read_bytes()
    marker=b"## Historical datasets and implementation"
    prefix=("The independent-v1 study reports nested key and scenario-family CV as its primary evidence. "
            "Carved and fresh Test are labeled second-look reference evaluations. See "
            "[training and dependency inventory](results/gnn012-common-dkg-26-v1/runs/independent-v1/TRAINING_PARAMS.md).\n\n").encode()
    if marker not in raw:
        raise ValueError("README marker missing")
    p.write_bytes(raw.replace(marker,prefix+marker,1))
    with (ROOT/"DECISIONS.md").open("a",encoding="utf-8") as f:
        f.write("\n47. Preserve the complete pre-independence report and make nested key and family CV the primary estimate for the 26-class DKG cohort.\n"
                "48. Keep the GNN2 independent P0 ranker free of GNN1 or GNN0 predictions. Report Sequential and fused methods separately.\n"
                "49. Calibrate temperature and operating thresholds on nested Train-origin OOF. The independent-v1 protocol authorizes one pass per historical Test after configuration lock. This exception to decision 42 is restricted to independent-v1. Label both scores second-look reference only.\n")
    write(PACKAGE/"dkg-all-partitions.json",dkg)
    write(PACKAGE/"protected-sha256-after.json",hashes)
    write(PACKAGE/"numeric-audit.json",{"status":"PASS","checked":len(LEDGER),"entries":LEDGER,"report_sha256":sha(report)})
    finish(PACKAGE)
    status(f"Independent-v1 7 RAN · báo cáo thống nhất, {len(LEDGER)} đối chiếu số; {len(hashes)} SHA-256 khớp.")


if __name__=="__main__":
    main()
