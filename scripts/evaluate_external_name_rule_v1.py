"""Evaluate the committed external labels once with the frozen L1 rule."""
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from statistics import mean
import subprocess

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"runs/rcaeval-v2/name-rule-external"
LABELS=("edge-api","security","business","data","messaging","support")
PREDICTIONS=(*LABELS,"unknown")
RULE_COMMIT="657455f"
LABEL_COMMIT="929c44e75c5ba8e71ac9c0a82ae09f88a9b62ad5"
RULE_HASH="907634b50abaadca34eeb36e4f0885adc6d4ae38254d98b9f6acb9e290a8752e"
DEV={"f1":.912,"assigned_accuracy":.974,"coverage":.854}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_committed(path, commit):
    rel=path.relative_to(ROOT).as_posix()
    committed=subprocess.check_output(["git","show",f"{commit}:{rel}"],cwd=ROOT)
    return hashlib.sha256(committed).hexdigest()==digest(path)


def preflight():
    path=BASE/"EXTERNAL_LABELS_v1.csv"
    sidecar=BASE/"EXTERNAL_LABELS_v1.sha256"
    rule=ROOT/"scripts/name_rule_v1.py"
    if not (verify_committed(path,LABEL_COMMIT) and verify_committed(sidecar,LABEL_COMMIT)
            and verify_committed(rule,RULE_COMMIT) and digest(rule)==RULE_HASH):
        raise RuntimeError("Committed inputs differ")
    if digest(path)!=sidecar.read_text().split()[0]:
        raise RuntimeError("Label checksum mismatch")
    with path.open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==85 and len({(r["system"],r["service"]) for r in rows})==85
    assert all(r["label_L1"] in LABELS for r in rows)
    assert len({r["system"] for r in rows})==6
    assert sum("[ambiguous]" in r["note"] for r in rows)==5
    return rows,digest(path)


def metrics(rows):
    confusion=Counter((r["label_L1"],r["prediction"]) for r in rows)
    support=Counter(r["label_L1"] for r in rows)
    assigned=sum(r["prediction"]!="unknown" for r in rows)
    correct=sum(confusion[c,c] for c in LABELS)
    f1=mean(2*confusion[c,c]/(support[c]+sum(confusion[t,c] for t in LABELS))
            for c in LABELS if support[c])
    return dict(n=len(rows),assigned=assigned,correct=correct,review=sum(r["review"] for r in rows),
                unknown=len(rows)-assigned,coverage=assigned/len(rows),accuracy=correct/len(rows),
                assigned_accuracy=correct/assigned if assigned else None,f1=f1,support=support,matrix=confusion)


def aggregate(per_system):
    out={}
    for k in ("n","assigned","correct","review","unknown","coverage","accuracy","assigned_accuracy","f1"):
        valid=[r[k] for r in per_system if r[k] is not None]
        out[k]=mean(valid) if valid else None
    out["support"]={k:mean(r["support"][k] for r in per_system) for k in LABELS}
    out["matrix"]={(t,p):mean(r["matrix"][t,p] for r in per_system) for t in LABELS for p in PREDICTIONS}
    return out


def table(headers,rows):
    return ["| "+" | ".join(headers)+" |","|"+"|".join("---" for _ in headers)+"|",
            *["| "+" | ".join(map(str,r))+" |" for r in rows]]


def num(x):
    return str(int(x)) if float(x).is_integer() else f"{x:.2f}"


def percent(x):
    return f"{100*x:.2f}%" if x is not None else "—"


def render(rows, label_hash):
    lines=["# Đánh giá danh mục ngoài — name_rule_v1","",
           f"- Commit nhãn: `{LABEL_COMMIT}`.",
           f"- SHA-256 nhãn: `{label_hash}`.",
           f"- SHA-256 quy tắc: `{RULE_HASH}`.",
           "- Quy tắc cố định được áp dụng một lần trên 85 tên chuẩn hóa. Hai phạm vi bên dưới dùng cùng dự đoán.",
           "- Unknown được tính là dự đoán sai khi tính accuracy và làm giảm recall khi tính macro-F1. Macro-F1 là trung bình F1 trên các lớp có nhãn tham chiếu trong mỗi phạm vi.",
           "- Trung bình hệ thống cho mỗi hệ thống trọng số bằng nhau. Số lượng và ma trận tại dòng đó là trung bình số đếm theo hệ thống. Tổng gộp chấm từng dịch vụ trên tổng tập.",
           "- Mốc dev dùng macro-F1 L1 0,912, đúng trên phần đã gán 97,4% và độ phủ 85,4%.",
           "- Nhãn out-of-taxonomy chỉ áp dụng cho L2 của Memcached và SQL Server. Các dịch vụ này vẫn được chấm L1.",
           "- Năm ca cần xác nhận ranh giới vai trò được đánh dấu ambiguous trước khi chấm.",""]
    systems=sorted({r["system"] for r in rows})
    for caption,selected in [("Tất cả dịch vụ",rows),("Bỏ 5 ca ambiguous",[r for r in rows if not r["ambiguous"]])]:
        system_stats=[(s,metrics([r for r in selected if r["system"]==s])) for s in systems]
        grouped=system_stats+[("Trung bình hệ thống",aggregate([r for _,r in system_stats])),("Tổng gộp",metrics(selected))]
        lines.extend(["## "+caption,""])
        lines.extend(table(["Phạm vi","N","Đã gán","Độ phủ","Đúng trên phần đã gán","Review","Unknown","Macro-F1 L1","Accuracy L1"],
                           [(s,num(r["n"]),num(r["assigned"]),percent(r["coverage"]),percent(r["assigned_accuracy"]),
                             num(r["review"]),num(r["unknown"]),f'{r["f1"]:.4f}',percent(r["accuracy"])) for s,r in grouped]))
        lines.extend(["","### Số mẫu theo nhãn tham chiếu",""])
        lines.extend(table(["Phạm vi",*LABELS],[(s,*[num(r["support"][k]) for k in LABELS]) for s,r in grouped]))
        pooled=grouped[-1][1]
        delta=[pooled[k]-v for k,v in DEV.items()]
        lines.extend(["",f"Chênh lệch tổng gộp ngoài trừ dev là **{delta[0]:+.4f}** macro-F1 L1, "
                      f"**{delta[1]*100:+.2f} điểm phần trăm** độ đúng trên phần đã gán và "
                      f"**{delta[2]*100:+.2f} điểm phần trăm** độ phủ.","",
                      "### Ma trận nhầm lẫn","",
                      "Hàng là nhãn tham chiếu. Cột là dự đoán. Các hàng có số mẫu bằng 0 vẫn được hiển thị.",""])
        for s,r in grouped:
            lines.extend(["#### "+s,""])
            lines.extend(table(["Nhãn L1",*PREDICTIONS],[(t,*[num(r["matrix"][t,p]) for p in PREDICTIONS]) for t in LABELS]))
            lines.append("")
    for caption,select in (("Gán sai",lambda r:r["prediction"] not in (r["label_L1"],"unknown")),
                            ("Unknown",lambda r:r["prediction"]=="unknown")):
        subset=sorted((r for r in rows if select(r)),key=lambda r:(r["system"],r["service"]))
        lines.extend([f"## {caption} ({len(subset)})",""])
        lines.extend(table(["Hệ thống","Dịch vụ","L1 tham chiếu","Dự đoán","Review","Ambiguous"],
                           [(r["system"],r["service"],r["label_L1"],r["prediction"],
                             "có" if r["review"] else "—","có" if r["ambiguous"] else "—") for r in subset]))
        lines.append("")
    return "\n".join(lines)


def main():
    rows,label_hash=preflight()
    marker=BASE/"EVALUATION_v1.json"
    with marker.open("x",encoding="utf-8") as f:
        json.dump(dict(started=datetime.now(timezone.utc).isoformat(),label_commit=LABEL_COMMIT,
                       labels_sha256=label_hash,rule_sha256=RULE_HASH,n=len(rows)),f,indent=2)
        f.write("\n")

    from name_rule_v1 import classify

    predictions=[]
    for row in rows:
        prediction,review=classify(row["service"])
        predictions.append({**row,"prediction":prediction,"review":review,"ambiguous":"[ambiguous]" in row["note"]})
    with (BASE/"PREDICTIONS_v1.csv").open("x",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    with (BASE/"RESULTS_v1.md").open("x",encoding="utf-8") as f:
        f.write(render(predictions,label_hash))
    for rows in (predictions,[r for r in predictions if not r["ambiguous"]]):
        result=metrics(rows)
        print({k:v for k,v in result.items() if k not in ("matrix","support")})


if __name__=="__main__":
    main()
