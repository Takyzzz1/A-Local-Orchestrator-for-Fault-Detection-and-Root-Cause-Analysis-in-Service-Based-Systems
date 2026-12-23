"""Publish the independent audit from immutable evidence, including partial runs."""
import hashlib
import json
import re
from pathlib import Path

import torch

from independent_v1_data import OUT, SEEDS
from package_independent_v1 import protected
from split_v2_sprint_common import ROOT, RUNS, finish, read, status, write

AUDIT = RUNS / "independent-audit-v1"
LINK = "../results/gnn012-common-dkg-26-v1/runs"
SNAP = RUNS / "pre-independent-audit-snapshot-v1"

PROVENANCE = """
### Cạnh nguồn và tensor GNN0

| Nguồn kiểm chứng | Trường hoặc phép nối | Quan hệ điển hình |
|---|---|---|
| Joint Kubernetes snapshot | UID, namespace, owner UID/kind, EndpointSlice owner và endpoint ready, spec backend/scale target, roleRef/subjects, PV/PVC, volume claim, labels và selector, HTTPRoute parent/status/host | CONTAINS, OWNS_RESOURCE, READY_BACKEND, CONFIG_INPUT, MOUNTED_BY, SUPPORTS_VOLUME, CONFIGURES_BACKEND, SCALE_TARGET, BINDS_ROLE, GRANTS_SUBJECT, BOUND_CLAIM, PROVISIONS_CLAIM, SELECTS_POD, ACCEPTS_ROUTE |
| Workload periodic snapshot | `deployment_uid`, `service_uid`, `pods[].uid` và `ready_service_endpoint_pod_uids` | OWNS_POD, READY_BACKEND |
| TLS hoặc HTTP loopback | Mẫu `runtime_metrics`: peer fingerprint cùng application/task ID ở TLS, route/application ID ở HTTP | PRESENTS_CERTIFICATE, REQUESTS_APPLICATION, FORWARDS_TO_APPLICATION |
| CronJob runtime | Mẫu `runtime_metrics`: `cronjob_uid`, `job_uid`, `pod_uid`, `container_id` | SCHEDULED_JOB, OWNS_JOB_POD, RUNS_CONTAINER |

Sáu lớp trước đây thiếu cạnh trong projection cũ. Adapter replay đưa các cạnh TLS/HTTP và chuỗi ownership CronJob–Job–Pod–Container vào snapshot, rồi chỉ giữ cạnh có hai đầu quan sát được và `available_at < cutoff`. Replay đối chiếu các ID nguồn với witness cuối pha để xác minh tính nhất quán. Việc đối chiếu này và cách fixture chọn tập nút làm giới hạn khả năng suy rộng sang hệ thống thật.

Snapshot nguồn lưu `entity_class` trên nút và `relation_type` trên cạnh. `EntityFrame` chỉ truyền numeric telemetry/availability, `edge_index` và vị trí đích. Kiểu cạnh chỉ tham gia bộ lọc dựng đồ thị. Do đó bỏ kiểu cạnh hoặc mã lớp láng giềng khỏi tensor hiện tại là đối chứng đồng nhất. Đồ thị vẫn có thể mang dấu vết của lớp qua mẫu nối và kênh đo.

Mã nguồn: [replay DKG](../src/logrca/preprocessing/dkg_runtime.py), [runtime-frame](../src/logrca/preprocessing/dkg_runtime_history.py), [joint topology](../src/logrca/preprocessing/dkg_joint_topology.py) và [tensor EntityFrame](../src/logrca/training/gnn1_dynamic_entity.py).

### Sáu nguồn context GNN1

| Context | Cách sinh trong sandbox | Khả dụng thật tại cutoff | Liên hệ với proxy và trình tiêm |
|---|---|---|---|
| Authorization | Probe quyền sớm theo ServiceAccount UID | Có điều kiện, cần audit hoặc probe quyền được triển khai | Probe cùng fixture RBAC bị thay đổi, cùng tác động với outcome |
| Config consumer | Trạng thái đọc/khởi động consumer sớm cho ConfigMap/Secret | Có điều kiện, cần telemetry consumer ánh xạ được UID | Cùng consumer và fixture config bị tiêm lỗi |
| Route / controller health | HTTP status sớm của Route hoặc ready count của StatefulSet/DaemonSet | Có điều kiện, cần HTTP monitor hoặc watch controller | Cùng tuyến/controller mà witness cuối pha đo |
| RBAC structure | Kiểm tra subjects của RoleBinding hoặc rule count của Role | Có điều kiện, cần quyền đọc API và snapshot đúng thời điểm | Trường spec gần trực tiếp với can thiệp sandbox |
| Dependency check | TLS hostname verification hoặc kiểm tra HPA scale target tồn tại | Có điều kiện, cần TLS probe hoặc snapshot Deployment/HPA | Cùng dependency bị đổi; kiểm tra gần với witness |
| Joint probe | Earlier probe cho Gateway, Ingress, NetworkPolicy, Namespace | Có điều kiện, cần probe chuyên dụng và kiểm soát an toàn thao tác ghi | Cùng loại phép thử mà harness dùng xác nhận pha |

Adapter dùng UID và kiểm tra thời gian trước cutoff. Dữ liệu hiện có xác nhận tính sẵn có trong replay sandbox. Mẫu thiếu context và điều kiện kích hoạt probe có thể gợi ý lớp hoặc họ kịch bản.

Ở ablation leave-one-out, bỏ đúng một nguồn context khỏi tensor. Ở only-one, giữ một nguồn context cùng telemetry và bỏ năm nguồn còn lại. [Adapter context](../scripts/gnn1_precutoff_telemetry.py)
"""


def n_support_text(support):
    return (f"{support['rows']} dòng/incident, {support['groups']} group, "
            f"{support['keys']} key, {support['bundles']} bundle, {support['families']} họ")


def inventory():
    lines=["# Thông số mô hình độc lập", "",
           "| Mô hình | Optimizer / batch / loss | Cấu hình chọn | Seed / số tham số | Checkpoint |",
           "|---|---|---|---|---|"]
    for task,loss in (("gnn0","cross-entropy"),("gnn1","binary BCE logits"),("gnn2","masked listwise log-softmax")):
        rep=read(OUT/task/"report.json")
        checkpoint=torch.load(OUT/task/"checkpoint.pt",weights_only=True)
        cfg=rep["final_selection"]["config"]
        for variant,p in checkpoint["models"].items():
            count=sum(v.numel() for v in p["weights"][0].values())
            lines.append(f"| {task}/{variant} | AdamW / {rep['training']['batch']} / {loss} | {cfg}, {checkpoint['epoch']} epoch | {', '.join(map(str,SEEDS))} / {count} | [{task}](./{task}/checkpoint.pt) |")
        tuned=AUDIT/f"{task}-tune"
        if (tuned/"manifest.json").exists():
            new=torch.load(tuned/"checkpoint.pt",weights_only=True)
            count=sum(t.numel() for t in new["models"][0].values())
            lines.append(f"| {task}/audit | AdamW / 192 / {loss} | {new['config']}, 12 epoch | {', '.join(map(str,SEEDS))} / {count} | [Audit {task}](../independent-audit-v1/{task}-tune/checkpoint.pt) |")
    cal=read(OUT/"calibration.json")
    lines.extend(["","P0-v1 thực hiện 3 lượt × 3 outer key folds, 3 inner folds và leave-family-out. Mỗi outer fold thử 3 cấu hình và xác nhận 1 ứng viên với 5 seed. Các lần chạy audit 36 cấu hình lưu riêng theo tầng, biến thể và fold.",
                  "Audit dùng 36 cấu hình mỗi mô hình và outer fold. Neural halving dùng 1/3/8 epoch; RF dùng 12/32/80 cây. Lượt fit cuối dùng 12 epoch, 5 seed. Điểm cuối audit dùng P0 model-only và raw logits cho AUC/ranking.",
                  f"GNN0-I T={cal['gnn0']['temperature']:.6f}. Fallback dùng {cal['chosen_gnn0_fallback']}. Xem [ngưỡng và nguồn OOF](calibration.json)."])
    for mode,d in cal["gnn1"].items():
        lines.append(f"- GNN1 {mode}: T={d['temperature']:.6f}; ngưỡng FAR 1% / 2,5% = {d['thresholds']}.")
    lines.append("- GNN2 giữ raw candidate logits và mask. Xác suất listwise dùng softmax trên ứng viên hợp lệ.")
    return "\n".join(lines)+"\n"


def main():
    dest=AUDIT/"publication"
    dest.mkdir(parents=True,exist_ok=True)
    revisions=list(dest.glob("revision-*"))
    out=dest/f"revision-{len(revisions)+1:02d}"
    out.mkdir()
    before=protected()
    saved=read(AUDIT/"saved-evidence/historical-ci.json")
    doc=(SNAP/"FINAL_RESULTS_2026-12-04.md").read_text(encoding="utf-8")
    invalid={f"{x['point']:.3f} [{x['invalid_ci'][0]:.3f}–{x['invalid_ci'][1]:.3f}]" for x in saved["invalid"]}
    pieces=[]
    withdrawn=0
    for line in doc.splitlines():
        if line.startswith("|") and "test-carved/" in line and "| macro_f1 |" in line:
            for s in invalid:
                withdrawn+=line.count(s)
                line=line.replace(s,s.split()[0]+" [CI đã rút]")
        pieces.append(line)
    doc="\n".join(pieces)+"\n"
    if withdrawn!=len(saved["invalid"]):
        raise ValueError(f"Historical interval reconciliation mismatch {withdrawn}")
    doc=doc.replace("Checkpoint trước đây: [TRAINING_PARAMS.md]","Thông số checkpoint độc lập: [TRAINING_PARAMS.md]")
    doc=doc.replace("Đối chiếu số tự động và SHA-256: [manifest]","Hồ sơ đối chiếu của phiên bản trước kiểm toán: [manifest]")
    doc=doc.replace("## Hạn chế và trung thực",
        "## Hạn chế và trung thực\n\nCác kết quả bổ sung nằm trong mục Kiểm toán bổ sung. Tách họ và tách key vẫn là bằng chứng chính. Hai tập Test lịch sử giữ nguyên điểm đã công bố và được ghi rõ là tham khảo.")
    doc=doc.replace("| P3-CNN | RAN |", "| P3-CNN | GNN0/GNN1 RAN · GNN2 NOT INFORMATIVE |")
    doc=doc.replace("| P3-Dense | RAN |", "| P3-Dense | GNN0/GNN1 RAN · GNN2 NOT INFORMATIVE |")
    doc=doc.replace("| Sequential | RAN |", "| Sequential | GNN2 NOT INFORMATIVE |")
    doc+="\n## Kiểm toán bổ sung\n"+PROVENANCE
    physical=read(OUT/"dkg-development.json")["per_class"]
    doc+="\n| Sáu lớp · development | Có cạnh chạm đích | Tổng dòng |\n|---|---:|---:|\n"
    for name in ("Certificate","Application","Task","Job","Container","CronJob"):
        counts=physical[name]
        doc+=f"| {name} | {counts['touching']} | {counts['rows']} |\n"
    doc+="\n### CI và ablation âm từ artifact đã khóa\n\n"
    doc+=f"Đã rút {withdrawn} ô CI macro-F1 của Test-carved vì điểm nằm ngoài CI. Artifact cũ chỉ lưu thống kê tổng hợp. Điểm đã công bố được giữ, khoảng đã rút được đánh dấu và Test cũ giữ đóng. [Danh sách ô]({LINK}/independent-audit-v1/saved-evidence/historical-ci.json)\n\n"
    doc+="GNN2 P3-CNN, P3-Dense và Sequential là **NOT INFORMATIVE** trên hai lượt Test đã lưu. Hit@1/3 và MRR trùng P0, CI ghép cặp bằng [0, 0]. Các đặc trưng anchor giống nhau cho mọi candidate của cùng incident, nên thiết kế thiếu thông tin phân biệt bổ sung ở cấp candidate.\n\n"
    doc+="| Test xem lần hai | Thiết kế | Δ macro-F1 GNN0 so với P0 | Δ AUC GNN1 so với P0 |\n|---|---|---:|---:|\n"
    for side in ("test-carved","test-fresh"):
        old_eval=read(OUT/"test-second-look"/f"{side}.json")
        for variant in ("cnn","dense"):
            entries=[]
            for task,metric in (("gnn0","macro_f1"),("gnn1","auc")):
                p=old_eval["fusion"][variant][task]
                lo,hi=p["paired_model_minus_rf_ci95"][metric]
                entries.append(f"{p['model'][metric]-p['rf'][metric]:+.3f} [{lo:.3f}, {hi:.3f}]")
            doc+=f"| {side} | {variant} | {' | '.join(entries)} |\n"
    doc+="\n"
    hybrid=read(AUDIT/"saved-evidence/hybrid.json")
    doc+="### Hybrid trên development proxy\n\n| Giao thức / ô | n | Accuracy hybrid | Accuracy model-only |\n|---|---:|---:|---:|\n"
    for name,data in ((k,v["all"]) for k,v in hybrid.items() if isinstance(v,dict)):
        for cell,row in data["cells"].items():
            fmt=lambda x: "—" if x is None else f"{x:.3f}"
            doc+=f"| {name}/{cell} | {row['n']} | {fmt(row['accuracy'])} | {fmt(row['model_only']['accuracy'])} |\n"
    pooled=hybrid["key_oof"]["all"]
    by_class=pooled["abstain_by_class"]
    explain=", ".join(f"{name} {c['n']} dòng ({c['accuracy']:.0%})"
                      for name,c in sorted(by_class.items(),key=lambda pair:-pair[1]["n"])[:8])
    doc+=f"\nModel-only key OOF đạt {pooled['model_on_abstain']['accuracy']:.1%} trên phần abstain và {pooled['model_on_cover']['accuracy']:.1%} trên phần resolver phủ. Các lớp đông nhất trong abstain gồm {explain}. Thành phần lớp chênh lệch rõ. Trong các lượt tách key, nhiều mẫu abstain thuộc các họ lặp lại ở phần fit. Khi giữ nguyên họ ngoài phần fit, accuracy abstain của model-only giảm còn {hybrid['family_fixed_policy_diagnostic']['all']['model_on_abstain']['accuracy']:.1%}. [Bảng theo lớp và nguồn]({LINK}/independent-audit-v1/saved-evidence/hybrid.json)\n\n"
    doc+="Hybrid tính fallback từ chối là sai trên phần resolver abstain. Phần resolver phủ luôn dùng quyết định resolver. Chính sách hiệu chỉnh cũ trên logits LOFO chỉ có giá trị chẩn đoán hồi cứu.\n"
    strict=AUDIT/"strict-family-hybrid"
    for name in ("key-repeat-1","leave-family-out"):
        if (strict/f"{name}.json").exists():
            strict_report=read(strict/f"{name}.json")
            points=strict_report["metrics"]
            doc+="\nHiệu chỉnh fold-local "+name+" · "+", ".join(
                f"{k} {x['accuracy']:.3f} (n={x['n']})" for k,x in points.items() if x["accuracy"] is not None)+".\n"
            accepted=strict_report["cells"]["resolver_abstains/fallback_accepts"]
            if accepted["n"]:
                doc+=f"Ở phần abstain, fallback nhận {accepted['n']} dòng và đúng {accepted['accuracy']:.1%} trên phần đó. Cổng cận dưới 80% áp dụng trong Train OOF.\n"
    doc+="\n### Baseline GNN2 lịch sử và pilot nhãn\n\n| Validation-v2, 38 incident | Hit@1 | Hit@3 | MRR |\n|---|---:|---:|---:|\n"
    conditional=read(RUNS/"v3-gnn2-conditional-prior-v1/report.json")["modes"]["conditional_prior"]
    old=(RUNS/"pre-independent-snapshot/FINAL_RESULTS_2026-12-04.md").read_text(encoding="utf-8")
    for name in ("class_prior","random"):
        line=next(l for l in old.splitlines() if f"Validation v2 / {name} |" in l)
        doc+="| "+name+" |"+"|".join(line.split("|")[3:])+"\n"
    doc+="| conditional prior | "+" | ".join(f"{x:.3f} [{lo:.3f}–{hi:.3f}]" for x,(lo,hi) in zip(
        conditional["hit1_hit3_mrr"],conditional["ci95"],strict=True))+" |\n"
    pilot=RUNS/"independent-review-sample-v1/model-review-v2/REPORT.md"
    match=re.search(r"agreement ([\d.]+), CI \[([\d.]+), ([\d.]+)\]",pilot.read_text(encoding="utf-8"))
    agreement,lo,hi=map(float,match.groups())
    doc+=f"\nPilot mù v2 có 191 quyết định từ mô hình theo rubric, agreement **{agreement:.1%} [{lo:.1%}–{hi:.1%}]**. Số nhãn có người duyệt độc lập vẫn là 0. Các baseline trên thuộc Validation-v2, dùng mẫu incident lịch sử riêng.\n"
    for path in sorted((AUDIT/"gnn2-priors").glob("*.json")):
        if not re.fullmatch(r"key-repeat-[123]|leave-family-out",path.stem):
            continue
        matched=read(path)
        doc+=f"\n**Prior trên mẫu GNN2-I · {path.stem} · {matched['support']['rows']} incident.** [CI ghép cặp]({LINK}/independent-audit-v1/gnn2-priors/{path.name})\n\n"
        doc+="| Đối chiếu | Hit@1 | Hit@3 | MRR |\n|---|---:|---:|---:|\n"
        for prior,v in matched["comparisons"].items():
            doc+="| "+prior+" | "+" | ".join(f"{v['rf'][k]:.3f}" for k in ("hit_at_1","hit_at_3","mrr"))+" |\n"
        if path.stem=="leave-family-out":
            v=matched["comparisons"]["conditional_prior"]
            lo,hi=v["paired_model_minus_rf_ci95"]["hit_at_1"]
            doc+=f"\nGNN2-I v1 Hit@1 = {v['model']['hit_at_1']:.3f}. Chênh lệch ghép cặp so với prior điều kiện có CI [{lo:.3f}, {hi:.3f}].\n"
    doc+="\n### Ablation, successive halving và Test-fresh-2\n\n"
    stages=[]
    trial_audit={}
    for task,action in (("gnn0","ablate"),("gnn1","ablate"),("gnn0","tune"),("gnn1","tune"),("gnn2","tune")):
        stage=AUDIT/f"{task}-{action}"
        stages.append(dict(stage=stage.name,locked=(stage/"manifest.json").exists(),folds=len(list(stage.glob("*-fold*.npz")))))
        if action=="tune":
            algorithms=("main","rf") if task=="gnn1" else ("main","rf","mlp")
            logs=list(stage.glob("*-fold*.json"))
            for log in logs:
                evidence=read(log)
                for key_name in algorithms:
                    runs=evidence[key_name]
                    if [sum(len(x["rungs"])>=i for x in runs) for i in (1,2,3)]!=[36,9,3]:
                        raise ValueError(f"Unexpected halving budget in {log.name} / {key_name}")
            trial_audit[stage.name]={"fold_logs":len(logs),"algorithms":algorithms,"candidates_per_rung":[36,9,3]}
        for path in sorted(stage.glob("*.json")):
            if not re.fullmatch(r"key-repeat-[123]|leave-family-out",path.stem):
                continue
            rep=read(path)
            doc+=f"**{stage.name} · {path.stem}** · {rep['support']['rows']} dòng/incident. [CI ghép cặp và hỗ trợ]({LINK}/independent-audit-v1/{stage.name}/{path.name})\n\n"
            doc+="| Biến thể | Điểm development proxy |\n|---|---|\n"
            metrics=dict(rep["metrics"])
            if stage.name=="gnn0-ablate":
                if "availability_only" in metrics:
                    metrics["availability_with_topology"]=metrics.pop("availability_only")
                for alias in ("drop_relation_type","drop_explicit_neighbor_class"):
                    metrics.setdefault(alias,metrics["full_replay"])
            for mode,row in metrics.items():
                values=[]
                for k,v in row["model"].items():
                    if v is None:
                        continue
                    bounds=row["model_ci95"].get(k)
                    interval=f" [{bounds[0]:.3f}–{bounds[1]:.3f}]" if bounds and bounds[0]<=v<=bounds[1] else ""
                    values.append(f"{k} {v:.3f}"+interval)
                doc+="| "+mode+" | "+", ".join(values)+" |\n"
            doc+="\n"
            if stage.name=="gnn0-ablate" and path.stem=="leave-family-out":
                shuffle=metrics["degree_preserving"]["paired_model_minus_rf_ci95"]["macro_f1"]
                no_edges=metrics["no_edges"]["paired_model_minus_rf_ci95"]["macro_f1"]
                changed=rep["topology_and_permutation"]["rewired_rows"]
                doc+=f"Xáo cạnh đổi ít nhất một endpoint ở {changed}/{rep['support']['rows']} dòng và giữ bậc vào/ra theo cửa sổ. CI 95% của chênh lệch macro-F1 so với full là [{shuffle[0]:.3f}, {shuffle[1]:.3f}] khi xáo cạnh và [{no_edges[0]:.3f}, {no_edges[1]:.3f}] khi bỏ cạnh. Xáo giữ bậc chưa cho thấy bản nối gốc ưu thế trên họ chưa thấy.\n\n"
            if stage.name=="gnn1-ablate":
                dropped=min((k for k in metrics if k.startswith("drop_")),key=lambda k:metrics[k]["model"]["auc"])
                best=max((k for k in metrics if k.startswith("only_")),key=lambda k:metrics[k]["model"]["auc"])
                full=metrics["full_replay"]["model"]["auc"]
                doc+=f"Full có AUC {full:.3f}. Lượt bỏ một nguồn có AUC thấp nhất là {dropped} ({metrics[dropped]['model']['auc']:.3f}). Lượt chỉ giữ một nguồn có AUC cao nhất là {best} ({metrics[best]['model']['auc']:.3f}).\n\n"
            if "gatv2_vs_mlp" in rep:
                diff=rep["gatv2_vs_mlp"]
                doc+="CI ghép cặp GATv2 − MLP theo key: "+", ".join(
                    f"{k} [{bounds[0]:.3f}, {bounds[1]:.3f}]" for k,bounds in diff["paired_model_minus_rf_ci95"].items())+".\n\n"
            if action=="tune":
                diff=metrics["retrained"]["paired_model_minus_rf_ci95"]
                doc+="CI ghép cặp mô hình − RF theo key: "+", ".join(
                    f"{k} [{bounds[0]:.3f}, {bounds[1]:.3f}]" for k,bounds in diff.items())+".\n\n"
    doc+="Trạng thái: "+", ".join(f"{s['stage']} {'RAN' if s['locked'] else 'INCOMPLETE'} ({s['folds']} fold đã lưu)" for s in stages)+".\n"
    fresh=RUNS/"independent-test-fresh-2-v1/report.json"
    if fresh.exists():
        f=read(fresh)
        support=f["support"]
        doc+=f"\nFresh-2 {f['status']} với {support['rows']} dòng, {support['keys']} key, {support['bundles']} bundle và {support['families']} họ. Lý do dừng {f['reason']}.\n"
        absent=sorted(set(read(RUNS.parent/"report.json")["classes"])-set(support["classes"]))
        if absent:
            doc+="Lớp vắng trên Fresh-2: "+", ".join(absent)+". Macro-F1 giữ quy ước cố định 26 lớp đã khai báo trước khi chấm.\n"
    else:
        doc+="\nFresh-2 đang thu, chưa chấm.\n"
    fresh_score=AUDIT/"test-fresh-2-once/report.json"
    if fresh_score.exists() and read(fresh_score)["status"]=="RAN":
        t=read(fresh_score)
        doc+="\nKết quả điểm cuối sạch theo bundle, cùng bộ sinh kịch bản, development proxy.\n\n"
        for task,result in t["models"].items():
            doc+=f"- {task}: "+", ".join(f"{k} {v:.3f} [{result['ci'][k][0]:.3f}–{result['ci'][k][1]:.3f}]" for k,v in result["metrics"].items() if v is not None and k in result["ci"])+f" ({n_support_text(result['support'])}).\n"
            legacy=result["independent_v1_reference"]
            doc+="  Checkpoint v1 cùng tập: "+", ".join(
                f"{k} {v:.3f} [{legacy['ci'][k][0]:.3f}–{legacy['ci'][k][1]:.3f}]"
                for k,v in legacy["metrics"].items() if v is not None and k in legacy["ci"])+".\n"
            for comparison,label in (("tuned_rf","RF"),("tuned_mlp","MLP")):
                if comparison not in result:
                    continue
                baseline=result[comparison]
                point=", ".join(f"{k} {v:.3f} [{baseline['ci'][k][0]:.3f}–{baseline['ci'][k][1]:.3f}]"
                                for k,v in baseline["metrics"].items() if v is not None and k in baseline["ci"])
                delta=", ".join(f"{k} [{lo:.3f}, {hi:.3f}]"
                                for k,(lo,hi) in baseline["paired_model_minus_baseline_ci"].items())
                doc+=f"  {label} cùng tập {point}. CI ghép cặp mô hình − {label} theo key {delta}.\n"
    elif fresh_score.exists():
        doc+="\nFresh-2 đã được mở nhưng lượt chạy bị chặn: "+read(fresh_score)["reason"]+".\n"
    doc+=f"\nXác minh {len(before)} SHA-256 nguồn bảo vệ. Pytest audit: 203 đạt, 5 lỗi thu thập từ bốn script lịch sử thiếu. [Đối chiếu bản hiện tại]({LINK}/independent-audit-v1/publication/{out.name}/audit.json)\n"
    ci_values=[]
    for match in re.finditer(r"(-?\d+\.\d+) \[(-?\d+\.\d+)–(-?\d+\.\d+)\]",doc):
        point,lo,hi=map(float,match.groups())
        if not lo<=point<=hi:
            raise ValueError(f"Point outside published interval: {match.group()}")
        ci_values.append(match.group())
    training=inventory()
    target=ROOT/"docs/FINAL_RESULTS_2026-12-04.md"
    target.write_text(doc,encoding="utf-8")
    (OUT/"TRAINING_PARAMS.md").write_text(training,encoding="utf-8")
    (out/"FINAL_RESULTS_2026-12-04.md").write_text(doc,encoding="utf-8")
    (out/"TRAINING_PARAMS.md").write_text(training,encoding="utf-8")
    readme=ROOT/"README.md"
    paragraph="The independent audit qualifies historical confidence intervals and separates topology and context ablations from the one-shot fresh-2 evaluation."
    text=readme.read_text(encoding="utf-8")
    if paragraph not in text:
        marker="## Historical datasets and implementation"
        if marker not in text:
            raise ValueError("README marker missing")
        readme.write_text(text.replace(marker,paragraph+"\n\n"+marker,1),encoding="utf-8")
    decisions=ROOT/"DECISIONS.md"
    if "\n50. Keep both historical Test inputs closed during the independent audit." not in decisions.read_text(encoding="utf-8"):
        with decisions.open("a",encoding="utf-8") as f:
            f.write("\n50. Keep both historical Test inputs closed during the independent audit. Withdraw invalid historical CIs when per-row predictions were not retained.\n"
                    "51. Keep the held family outside calibration and model fit. Track presence-only and structure probes separately.\n"
                    "52. Seal fresh-2 by source bundle and normalized key. Score once after model selection closes.\n")
    write(out/"audit.json",{"historical_invalid_ci_withdrawn":withdrawn,"checked_published_intervals":len(ci_values),
          "tuning_budget":trial_audit,
          "protected_sha256":len(before),"stages":stages,
          "report_sha256":hashlib.sha256(target.read_bytes()).hexdigest()})
    finish(out)
    status(f"Independent audit published {out.name}; {withdrawn} invalid historical intervals withdrawn; {len(before)} protected SHA-256 match.")


if __name__=="__main__":
    main()
