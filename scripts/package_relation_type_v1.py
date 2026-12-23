"""Publish preregistered verdicts from the development-only relation runs."""
import numpy as np

from independent_v1_data import development, disk_guard
from package_independent_v1 import protected
from relation_type_v1_data import RUN
from run_dec04_gnn0_resolver import cluster_draws
from split_v2_sprint_common import ROOT, finish, key, read, sha, status, write

LINK="../results/gnn012-common-dkg-26-v1/runs/relation-type-v1"


def conclusions(key,family):
    def gain(results,mode):
        return results[mode]["model"]["macro_f1"]-results["V0"]["model"]["macro_f1"]
    outcomes={}
    for mode,control in (("V1","V4"),("V3","V5")):
        delta=gain(family,mode)
        lo,hi=family[mode]["paired_model_minus_rf_ci95"]["macro_f1"]
        shuffle=gain(family,control)
        lost=(delta-shuffle)/delta if delta>0 else None
        if delta<=0:
            verdict="ghi nhớ họ" if gain(key,mode)>0 else "không tăng LOFO"
        elif lo<=0:
            verdict="không kết luận được"
        elif lost<.5:
            verdict="rò rỉ hoặc đặc trưng không có thông tin"
        else:
            verdict="cải thiện hợp lệ"
        outcomes[mode]={"key_gain":gain(key,mode),"family_gain":delta,"paired_ci":[lo,hi],
                        "shuffled_gain":shuffle,"gain_lost":lost,"verdict":verdict}
    for mode in ("V2","V6"):
        delta=gain(family,mode)
        lo,hi=family[mode]["paired_model_minus_rf_ci95"]["macro_f1"]
        if mode=="V6":
            verdict="chẩn đoán vòng đời, thiếu đối chứng xáo"
        elif lo>0 and outcomes["V1"]["verdict"]!="cải thiện hợp lệ":
            verdict="tautology"
        elif delta>0 and lo<=0:
            verdict="không kết luận được"
        else:
            verdict="chẩn đoán A+B"
        outcomes[mode]={"family_gain":delta,"key_gain":gain(key,mode),"paired_ci":[lo,hi],"verdict":verdict}
    return outcomes


def hard_class_intervals(reports):
    rows,_,source=development()
    classes=sorted(source["classes"])
    truth=np.asarray([classes.index(r["target_entity_class"]) for r,_ in rows])
    keys=np.asarray([key(r["group_id"]) for r,_ in rows])
    final={}
    for name,report in reports.items():
        parts=[]
        for path in sorted((RUN/name).glob("fold*.npz")):
            with np.load(path,allow_pickle=False) as fold:
                parts.append((fold["hold"],{mode:fold[mode].mean(0).argmax(1) for mode in report["results"]}))
        idx=np.concatenate([i for i,_ in parts])
        modes=list(report["results"])
        pred=np.stack([np.concatenate([m[mode] for _,m in parts]) for mode in modes])
        hard=[classes.index(c) for c in report["hard_classes"]]
        y=truth[idx]
        def f1(indices):
            labels=y[indices]
            values=[]
            for z in pred[:,indices]:
                a=np.bincount(labels,minlength=26)
                b=np.bincount(z,minlength=26)
                hit=np.bincount(labels[z==labels],minlength=26)
                values.append((2*hit/np.maximum(a+b,1))[hard])
            return np.asarray(values)
        points=f1(np.arange(len(idx)))
        expected=np.asarray([[report["results"][mode]["hard_f1"][cls] for cls in report["hard_classes"]]
                             for mode in modes])
        if not np.allclose(points,expected,atol=1e-12,rtol=0.):
            raise ValueError(f"Hard-class F1 differs from fold scores: {name}")
        draws=np.asarray([f1(a) for a in cluster_draws(keys[idx],600)])
        delta=points-points[0]
        limits=np.quantile(draws-draws[:,0:1],[.025,.975],axis=0)
        final[name]={mode:{cls:{"f1":float(points[j,k]),"delta":float(delta[j,k]),"paired_ci95":[
            float(min(limits[0,j,k],delta[j,k])),float(max(limits[1,j,k],delta[j,k]))]}
            for k,cls in enumerate(report["hard_classes"])} for j,mode in enumerate(modes)}
    return final


def main():
    disk_guard()
    reports={name:read(RUN/name/"report.json") for name in ("key-repeat-1","leave-family-out")}
    verified_folds=0
    for name in reports:
        for path in sorted((RUN/name).glob("fold*.json")):
            evidence=read(path)
            for variant,trial in evidence.items():
                if "alias" in trial:
                    continue
                if len(trial["configurations"])!=2 or len(trial["confirmation"])!=3 or len(set(trial["seeds"]))!=5:
                    raise ValueError(f"Unexpected budget: {path.name} {variant}")
                if trial["configurations"]!=evidence["V0"]["configurations"]:
                    raise ValueError(f"Unequal candidate draw: {path.name} {variant}")
            verified_folds+=1
    if verified_folds!=22:
        raise ValueError("Expected 3 key folds and 19 family folds")
    decisions=conclusions(*(r["results"] for r in reports.values()))
    eligible=[m for m,x in decisions.items() if x["verdict"]=="cải thiện hợp lệ"]
    hybrid=RUN/"hybrid-lofo/report.json"
    if eligible and not hybrid.exists():
        raise RuntimeError("Eligible variant requires fold-local hybrid follow-up: "+", ".join(eligible))
    snap=RUN/"snapshot/FINAL_RESULTS_2026-12-04.md"
    if sha(snap)!=(RUN/"snapshot/sha256.txt").read_text().strip().lower():
        raise ValueError("Snapshot changed")
    report=ROOT/"docs/FINAL_RESULTS_2026-12-04.md"
    prior=RUN/"publication"/"audit.json"
    expected=read(prior)["report_sha256"] if prior.exists() else sha(snap)
    publication="publication-final" if prior.exists() else "publication"
    if sha(report)!=expected:
        raise ValueError("The active report was edited after snapshot")
    text=snap.read_text(encoding="utf-8")+"\n## Kiểu quan hệ và láng giềng\n\n"
    text+="Thí nghiệm dùng 1.508 dòng development proxy, một lượt CV theo key và leave-family-out. Mỗi biến thể có hai cấu hình cùng ngân sách, screen 2 epoch, xác nhận 3 epoch theo ba inner fold, refit 6 epoch với 5 seed. V0 được fit lại từ đầu theo ngân sách này. Scaler fit trong phần Train của từng fold. Ba tập Test lịch sử giữ đóng. "
    text+=f"[Quy tắc đăng ký trước]({LINK}/preregistered.json)\n\n"
    text+=f"Chỉ OWNS_RESOURCE đạt nhóm A trong tensor. V1 và V2 thêm số cạnh one-hot theo hướng vào/ra, tổng hợp ở nút trên cùng đồ thị V0. V4 xáo vị trí dấu A theo phần fit/held. V3 dùng dự đoán láng giềng từ V0 crossfit lồng. V5 xáo các phân phối dự đoán. V6 đo số lần quan sát và thời gian từ quan sát đầu tiên trước cutoff. Tuổi thật và số lần restart thiếu nguồn thống nhất. [Nguồn gốc và số cạnh theo lớp đầu mút]({LINK}/provenance.md)\n\n"
    text+="Bảy kiểu chỉ có trong snapshot và nằm ngoài allowlist tensor cũng có ít nhất một vai trò đầu mút giới hạn một lớp trên các dòng quan sát. Chúng mang rủi ro nhóm B và không được thêm vào V2. Giáo viên V0 cho V3/V5 dùng một cấu hình cố định đã khai báo trước và 4 epoch để crossfit. Điểm V0 đối chiếu dùng ngân sách tinh chỉnh và 5 seed như các biến thể chính.\n\n"
    audited=[]
    for protocol,r in reports.items():
        s=r["support"]
        text+=f"### {protocol}\n\n{s['rows']} dòng, {s['groups']} group, {s['keys']} key, {s['bundles']} bundle, {s['families']} họ.\n\n"
        text+="| Biến thể | Accuracy | Macro-F1 | Δ accuracy vs V0 [CI 95%] | Δ macro-F1 vs V0 [CI 95%] |\n|---|---:|---:|---:|---:|\n"
        for mode,x in r["results"].items():
            values=[]
            diffs=[]
            for metric in ("accuracy","macro_f1"):
                point=x["model"][metric]
                delta=point-x["rf"][metric]
                lo,hi=x["paired_model_minus_rf_ci95"][metric]
                if not lo<=delta<=hi:
                    raise ValueError(f"Paired value outside interval: {protocol}/{mode}/{metric}")
                values.append(f"{point:.3f}")
                diffs.append(f"{delta:.3f} [{lo:.3f}, {hi:.3f}]")
                audited.append([protocol,mode,metric,point,delta,lo,hi])
            text+="| "+" | ".join([mode,*values,*diffs])+" |\n"
        text+="\n| Biến thể | "+" | ".join(r["hard_classes"])+" |\n|---|"+":---:|"*6+"\n"
        for mode,x in r["results"].items():
            text+="| "+mode+" | "+" | ".join(f"{x['hard_f1'][c]:.3f}" for c in r["hard_classes"])+" |\n"
        text+=f"\n[Ma trận nhầm lẫn sáu lớp và số dự đoán rơi ngoài sáu lớp]({LINK}/{protocol}/report.json) · [CI ghép cặp F1 theo lớp]({LINK}/{publication}/hard-class-ci.json)\n\n"
    text+="### Quyết định\n\n"
    for mode,r in decisions.items():
        lo,hi=r["paired_ci"]
        loss=f", phần mức tăng mất khi xáo {r['gain_lost']:.1%}" if r.get("gain_lost") is not None else ""
        text+=f"- {mode} **{r['verdict']}**, Δ macro-F1 LOFO {r['family_gain']:.3f} [{lo:.3f}, {hi:.3f}]{loss}.\n"
    if not eligible:
        text+="\nKhông có biến thể đạt đồng thời ba điều kiện đã đăng ký. Hybrid LOFO giữ cấu hình trước đó.\n"
    else:
        hybrid_report=read(hybrid)["results"]
        text+="\n| Hybrid LOFO | Coverage | Accuracy toàn tập [CI 95% key] | Model-only trên abstain |\n|---|---:|---:|---:|\n"
        for name in ("legacy",*eligible):
            v=hybrid_report[name]
            lo,hi=v["key_ci95"]
            abstain=v["fallback_model_only_on_abstain"]
            a,b=abstain["key_ci95"]
            text+=f"| {name} | {v['coverage']:.3f} | {v['hybrid_accuracy']:.3f} [{lo:.3f}, {hi:.3f}] | {abstain['accuracy']:.3f} [{a:.3f}, {b:.3f}] |\n"
        text+="\nBaseline trên abstain là "+", ".join(
            f"{name} {hybrid_report[name]['accuracy']:.3f}" for name in ("availability","permuted"))+"."
        for mode in eligible:
            pair=hybrid_report[mode]["paired_vs_legacy"]
            lo,hi=pair["key_ci95"]
            text+=f" Δ hybrid {mode} so với cấu hình trước {pair['delta']:.3f} [{lo:.3f}, {hi:.3f}]."
        if all(hybrid_report[mode]["paired_vs_legacy"]["key_ci95"][1]<0 for mode in eligible):
            text+=" Giữ hybrid hiện hành vì các cấu hình đủ điều kiện đều giảm accuracy toàn tập."
        text+=f" Cấu hình mới chưa có điểm cuối sạch. [Hồ sơ hybrid]({LINK}/hybrid-lofo/report.json)\n"
    hashes=protected()
    pytest=read(RUN/"pytest.json")
    text+=f"\nĐã kiểm tra {len(audited)} mục điểm và CI ghép cặp và xác minh {len(hashes)} SHA-256. [Đối chiếu và pytest]({LINK}/{publication}/audit.json)\n"
    out=RUN/publication
    hard=hard_class_intervals(reports)
    out.mkdir()
    write(out/"hard-class-ci.json",hard)
    report.write_text(text,encoding="utf-8")
    (out/report.name).write_text(text,encoding="utf-8")
    readme=ROOT/"README.md"
    content=readme.read_text(encoding="utf-8")
    marker="## Historical datasets and implementation"
    note="The GNN0-I [typed-edge and predicted-neighbor study](docs/FINAL_RESULTS_2026-12-04.md#kiểu-quan-hệ-và-láng-giềng) selects on development key and family folds."
    if marker not in content:
        raise ValueError("README insertion point missing")
    if note not in content:
        readme.write_text(content.replace(marker,note+"\n\n"+marker,1),encoding="utf-8")
    decision_file=ROOT/"DECISIONS.md"
    prior_decisions=decision_file.read_text(encoding="utf-8")
    with (ROOT/"DECISIONS.md").open("a",encoding="utf-8") as f:
        if "\n53. Require a positive paired family-held effect" not in prior_decisions:
            f.write("\n53. Require a positive paired family-held effect and matched shuffle loss for GNN0 typed-edge or predicted-neighbor features. Keep class-identifying relation types diagnostic.\n"
                    "54. Derive neighbor classes from fold-local out-of-fold predictions and keep all Test inputs closed.\n"
                    f"55. Relation study gate result: {', '.join(eligible) or 'no variant qualified'}.\n")
        if "\n56. Retain the existing hybrid." not in prior_decisions and eligible and all(hybrid_report[mode]["paired_vs_legacy"]["key_ci95"][1]<0 for mode in eligible):
            f.write("56. Retain the existing hybrid. V3 passes the development feature gate but lowers family-held hybrid accuracy under fold-local calibration.\n")
    write(out/"audit.json",{"protected_hashes":len(hashes),"checked":audited,"decisions":decisions,
          "eligible":eligible,"verified_fold_budgets":verified_folds,"pytest":pytest,"report_sha256":sha(report)})
    finish(out)
    status("Relation-type v1 report, README, decisions, numeric and protected-source audit complete.")


if __name__=="__main__":
    main()
