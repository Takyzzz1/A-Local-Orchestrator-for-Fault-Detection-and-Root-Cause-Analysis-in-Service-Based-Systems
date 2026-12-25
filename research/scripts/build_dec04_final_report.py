"""Freeze the sprint report and verify that all protected source bytes match."""
import argparse
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from run_dec04_gnn0_resolver import DATASET

ROOT = DATASET.parents[1]
RUNS = DATASET/"runs"
LOCAL = timezone(timedelta(hours=7))
CUTOFF = datetime(2026,12,4,12,tzinfo=LOCAL)
LINK = "../results/gnn012-common-dkg-26-v1/runs"


def load(name,path="report.json"):
    p=RUNS/name/path
    return json.loads(p.read_bytes()) if p.is_file() else None


def score(value,ci=None):
    display=f"{value:.3f}"
    return display+f" [{ci[0]:.3f}–{ci[1]:.3f}]" if ci else display


def row(*cells):
    return "| "+" | ".join(str(c) for c in cells)+" |\n"


def table(*headers):
    return row(*headers)+row(*["---"]*len(headers))


def sublink(name,label=None,path="report.json"):
    return f"[{label or name}]({LINK}/{name}/{path})"


def verify_lineage(freeze):
    before=load("dec04-freeze-lineage-v1","before.json")
    manifest=json.loads((DATASET/"shared-dataset-manifest.json").read_bytes())
    corpus=[DATASET/n for n in ("entity-histories.jsonl","label-review.csv","shared-dataset-manifest.json")]
    for name in manifest["source_manifests_sha256"]:
        p=ROOT/"results"/name
        corpus.extend(p for p in p.rglob("*") if p.is_file())
    paths={p.relative_to(ROOT).as_posix():p for p in corpus}
    current={name:hashlib.sha256(p.read_bytes()).hexdigest() for name,p in sorted(paths.items())}
    if current!=before:
        raise ValueError("Protected lineage inventory or SHA-256 changed")
    with (freeze/"after.json").open("x",encoding="utf-8") as stream:
        json.dump(current,stream,indent=2)
    return manifest,current


def resolver_section(report):
    txt="## 1. Resolver GNN0\n\n"
    txt+="Bảng plural → lớp cố định theo API. Pod-path và fragment con abstain. Hai quy tắc bất đồng thì chuyển sang fallback. "
    txt+="Các resolver là phép đọc provenance. Accuracy trên dòng được phủ so với lớp proxy có chung lineage.\n\n"
    txt+=table("Split","Phương pháp","Phủ","Abstain","Accuracy trên phần phủ [CI group 95%]","Accuracy trên toàn mẫu")
    for protocol,item in report["results"].items():
        for mode,m in item["slices"]["all"].items():
            txt+=row(protocol,mode,f"{m['resolved_rows']}/{m['rows']}",m["abstain_rows"],
                     score(m["conditional_accuracy"],m["group_ci95"]["conditional_accuracy"]),
                     score(m["all_row_accuracy"]))
    primary=report["results"]["bundle"]
    r=primary["slices"]["all"]["union_resolver_only"]
    val=report["results"]["validation_reference"]
    txt+=f"\nCả hai quy tắc cùng phủ {primary['overlap']} dòng trên cohort và {val['overlap']} trên Validation, xung đột {primary['conflicts']}/{primary['overlap']}. "
    txt+=f"Độ phủ hợp trên cohort {score(r['coverage'],r['group_ci95']['coverage'])}. Fallback RF trên phần abstain có accuracy {score(primary['slices']['fallback_only']['model_only']['conditional_accuracy'],primary['slices']['fallback_only']['model_only']['group_ci95']['conditional_accuracy'])}. "
    txt+="Hybrid buộc dự đoán tất cả dòng fallback, chưa có quy tắc abstain cho độ tin cậy của mô hình. Ba seed 1305–1307 dành cho RF; các quy tắc tất định. "
    txt+=sublink("dec04-gnn0-resolver-v1","Per-class, confusion và log resolver")+"\n\n"
    return txt


def structure_section(report,hard):
    txt="## 2. GNN0 trên phần resolver abstain\n\n"
    txt+=table("Split","Mô hình","n","Accuracy [CI group 95%]","Accuracy lớp có trong fit")
    for proto,r in report["results"].items():
        for mode,d in r["slices"]["all_unresolved"].items():
            seen=r["slices"].get("classes_seen",{}).get(mode)
            txt+=row(proto,mode,d["rows"],score(d["conditional_accuracy"],d["group_ci95"]["conditional_accuracy"]),
                     score(seen["conditional_accuracy"],seen["group_ci95"]["conditional_accuracy"]) if seen else "—")
    h=report["results"]["bundle"]["slices"]["six_hard_classes"]
    count=sum(hard["indistinguishable_rows_by_class"].values())
    txt+=f"\nBa seed 1305–1307, chỉ fit trên phần resolver abstain của Train từng fold. Cả {count} lịch sử thuộc Certificate, Application, Task, Job, Container và CronJob thiếu nút đích, khóa spec và cạnh chạm đích; mỗi dòng có dòng khác lớp cùng group với telemetry đích trùng nhau. "
    txt+=f"Trên lát cắt này, holdout bundle cho accuracy {score(h['gatv2']['conditional_accuracy'],h['gatv2']['group_ci95']['conditional_accuracy'])} với GATv2, cùng điểm với RF, MLP và R-GCN. "
    txt+="Leave-family-out làm mất cả sáu lớp khỏi tập fit tương ứng. Thiếu bằng chứng cấu trúc theo đúng thực thể là giới hạn của các snapshot đã kiểm tra. "
    txt+=sublink("dec04-gnn0-structure-v1","F1 từng lớp và confusion matrix")+" · "+sublink("dec04-gnn0-hard-class-evidence-v1","Kiểm kê 195 dòng")+"\n\n"
    return txt


def gnn1_section(sources,paired):
    txt="## 3. GNN1 và báo động giả\n\n"
    if not sources:
        return txt+"Chưa có run GNN1 hoàn tất tại thời điểm đóng băng.\n\n"
    txt+="Ba seed 1305–1307. Mỗi outer Train dùng hai fold theo bundle để thử cấu hình, chọn epoch bằng early stopping theo AP và chọn ngưỡng từ điểm OOF. Ensemble logit và temperature chỉ dùng Train. "
    txt+="Telemetry thuần dùng telemetry đo được, delta/slope và z-score so với cửa sổ trước. Khối timing bổ sung dùng độ trễ quan sát và khoảng cách giữa cutoff, vốn chịu lịch thu thập sandbox.\n\n"
    txt+=table("Split","Đầu vào","AP [CI group]","AUC [CI group]","Recall tại ngưỡng OOF 1% / 2,5%","FAR thực 1% / 2,5%")
    for _,report in sources:
        for protocol, info in report["results"].items():
            for mode,slices in info["models"].items():
                x=slices["all"]
                m,c=x["metrics"],x["group_ci95"]
                txt+=row(protocol,mode,score(m["ap"],c["ap"]),score(m["auc"],c["auc"]),
                         f'{m["recall_far_1pct"]:.1%} / {m["recall_far_2_5pct"]:.1%}',
                         f'{m["far_1pct"]:.1%} / {m["far_2_5pct"]:.1%}')
    txt+="\nEpoch được chọn theo dải 1–16, patience 4. Bảng loss theo epoch, cấu hình lr/hidden/pos_weight/minibatch, lát cắt có và không có context và CI theo bundle nằm trong JSON. "
    txt+=" · ".join(sublink(n) for n,_ in sources)+"\n\n"
    if paired:
        txt+="So sánh cặp trên cùng dòng, ΔAUC = telemetry − RF phi-ngữ-nghĩa.\n\n"
        txt+=table("Split","ΔAUC [CI group 95%]","Diễn giải")
        for _,r in paired:
            for protocol,v in r["results"].items():
                lo,hi=v["paired_group_ci_auc_ap"][0]
                reading="Vượt RF trên lát cắt này" if lo>0 else ("Thấp hơn RF trên lát cắt này" if hi<0 else "CI bao gồm 0")
                txt+=row(protocol,score(v["delta_auc"],[lo,hi]),reading)
        txt+="\n"+" · ".join(sublink(n,"So sánh cặp") for n,_ in paired)+"\n\n"
    for name,r in sources:
        ref=r["results"].get("validation_reference")
        if not ref:
            continue
        txt+="Mục tiêu FAR trên Validation tham chiếu, tính theo khoảng 0,5–2 lần ngưỡng.\n\n"
        for mode,slices in ref["models"].items():
            m=slices["all"]["metrics"]
            checks=[.005<=m["far_1pct"]<=.02,.0125<=m["far_2_5pct"]<=.05]
            txt+=f'- **{mode}** có FAR {m["far_1pct"]:.1%} / {m["far_2_5pct"]:.1%}. Điều kiện hệ số 2: {"có" if checks[0] else "không"} / {"có" if checks[1] else "không"}.\n'
        txt+="\n"
    txt+="Calibration trên Train không bảo đảm FAR dưới dịch chuyển bundle. Số đo trên nhãn proxy chưa xác nhận phát hiện bất thường từ telemetry trên dữ liệu độc lập.\n\n"
    return txt


def gnn2_section(sources):
    txt="## 4. GNN2\n\n"
    if not sources:
        return txt+"Chưa có run xếp hạng mới hoàn tất tại thời điểm đóng băng.\n\n"
    txt+="Ba seed 1305–1307 cho ranker. GNN1 telemetry OOF lồng trong outer Train cung cấp điểm candidate; GNN0 OOF lồng chưa dựng và không dùng. "
    txt+="Khoảng cách đồ thị lấy từ triệu chứng proxy là tăng thời gian API-read quan sát trước cutoff. Các prefix score ngoài độ dài ba cửa sổ là chẩn đoán.\n\n"
    txt+=table("Split / lát cắt","Phương pháp","Hit@1 [CI group]","Hit@3 [CI group]","MRR [CI group]")
    for _,r in sources:
        for protocol,details in r["results"].items():
            for slice_name,sl in details.items():
                for mode,item in sl["models"].items():
                    if slice_name=="reference_key_match_58" and mode not in ("listwise_plus_pairwise","anomaly_only","symptom_distance_only"):
                        continue
                    m,c=item["metrics"],item["group_ci95"]
                    txt+=row(f"{protocol} / {slice_name} (n={sl['incidents']})",mode,
                             *[score(m[k],c[k]) for k in ("hit_at_1","hit_at_3","mrr")])
    txt+="\nHit@1 từng lớp, số candidate có anchor và CI bundle có trong các báo cáo. "
    txt+=" · ".join(sublink(n) for n,_ in sources)+"\n\n"
    return txt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-summary",required=True)
    args=parser.parse_args()
    report=ROOT/"docs/FINAL_RESULTS_2026-12-04.md"
    freeze=RUNS/"dec04-freeze-lineage-v1"
    if report.exists() or (freeze/"after.json").exists():
        raise FileExistsError("Sprint already closed")
    timestamp=datetime.now(LOCAL)
    manifest, hashes=verify_lineage(freeze)
    res=load("dec04-gnn0-resolver-v1")
    struct=load("dec04-gnn0-structure-v1")
    hard=load("dec04-gnn0-hard-class-evidence-v1")
    def available(names):
        return [(name,r) for name in names if (r:=load(name)) is not None]
    gnn1=available(("dec04-gnn1-nested-v1","dec04-gnn1-family-v1"))
    paired=available(("dec04-gnn1-telemetry-comparison-v1","dec04-gnn1-family-telemetry-comparison-v1"))
    gnn2=available(("dec04-gnn2-nested-ranking-v1","dec04-gnn2-family-ranking-v1"))
    text="# Kết quả đóng băng LogRCA — 2026-12-04\n\n"
    text+=f"Chốt kết quả lúc **{timestamp.strftime('%H:%M %d/%m/%Y')} (UTC+7)**; mốc dừng thí nghiệm **12:00 04/12/2026**. "
    text+="**Development proxy.** Cohort 26 lớp, 1.400 lịch sử, 36 bundle, 0/1.400 nhãn duyệt độc lập. Không mở Test. "
    text+="Giao thức chính là 5-fold GroupKFold theo bundle trên cohort gộp. Validation gốc dùng tham chiếu. Các CI là percentile bootstrap theo group 95%, trừ khi ghi khác; giữ riêng từng tầng.\n\n"
    text+=resolver_section(res) if res else "## Resolver\n\nChưa hoàn tất.\n\n"
    text+=structure_section(struct,hard) if struct and hard else "## GNN0 cấu trúc\n\nChưa hoàn tất.\n\n"
    text+=gnn1_section(gnn1,paired)+gnn2_section(gnn2)
    text+="## 5. Giới hạn và phần còn mở\n\n"
    text+=f"- Pytest: {args.test_summary}\n"
    text+="- GNN0 hybrid là tổ hợp provenance và mô hình. Phần resolver dùng chung nguồn với lớp proxy; độ phủ trên họ mới cần đo riêng.\n"
    text+="- GNN2 chỉ dùng rank cases có root tiêm lỗi và đủ lịch sử candidate. 58/24 là phân tầng theo khóa của split gốc trên các incident Validation. Chưa xác nhận chất lượng RCA với nhãn độc lập.\n"
    text+="- Không dựng GNN0 score OOF lồng trong cascade. GNN1 không nhận label lớp làm đầu vào; GNN2 chỉ dùng class tại baseline class-prior.\n"
    if not any(n=="dec04-gnn1-family-v1" for n,_ in gnn1):
        text+="- GNN1 leave-family-out chưa có artifact hoàn tất để báo số.\n"
    if not any(n=="dec04-gnn2-family-ranking-v1" for n,_ in gnn2):
        text+="- GNN2 leave-family-out chưa có artifact hoàn tất để báo số.\n"
    if not paired:
        text+="- So sánh cặp giữa telemetry và RF chưa có CI ghép cặp.\n"
    text+="\n## Xác minh lineage trước và sau\n\n"
    text+=f"SHA-256 khớp cho {len(hashes)} tệp, gồm cả tập tệp của {len(manifest['source_manifests_sha256'])} bundle. "
    text+=sublink("dec04-freeze-lineage-v1","SHA-256 đầu phiên","before.json")+" · "+sublink("dec04-freeze-lineage-v1","SHA-256 cuối phiên","after.json")+"\n\n"
    text+=table("Tệp","SHA-256 trước và sau")
    for name in ("entity-histories.jsonl","label-review.csv","shared-dataset-manifest.json"):
        text+=row(f"`{name}`",f"`{hashes[f'results/{DATASET.name}/{name}']}`")
    with report.open("x",encoding="utf-8") as stream:
        stream.write(text)
    print(report)


if __name__=="__main__":
    main()
