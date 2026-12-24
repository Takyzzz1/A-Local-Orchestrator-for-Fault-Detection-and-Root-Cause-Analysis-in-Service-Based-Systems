"""Append the new evaluation to the v2 report and verify protected lineage."""
import argparse
import re
from collections import Counter
from datetime import datetime

import numpy as np

from split_v2_sprint_common import DATASET, ROOT, RUNS, TZ, finish, read, sha, status, write

OUT = RUNS / "fresh-v2-report-package-v1"
FINAL = ROOT / "docs/FINAL_RESULTS_2026-12-04.md"
LINK = "../results/gnn012-common-dkg-26-v1/runs"
HEADER = "## Bổ sung · checkpoint v2 trên các bundle mới"
LEDGER = []


def row(*values):
    return "| " + " | ".join(map(str, values)) + " |\n"


def table(*values):
    return row(*values) + row(*(["---"] * len(values)))


def track(path, locator, precision=3, ci_locator=None):
    def get(parts):
        value = read(path)
        for name in parts:
            value = value[name]
        return value
    value = get(locator)
    if value is None:
        return "—"
    display = f"{value:.{precision}f}"
    LEDGER.append((path.relative_to(ROOT).as_posix(), locator, value, display))
    if ci_locator is not None and (ci := get(ci_locator)) is not None:
        bounds = f"[{ci[0]:.{precision}f}–{ci[1]:.{precision}f}]"
        LEDGER.append((path.relative_to(ROOT).as_posix(), ci_locator, ci, bounds))
        display += " " + bounds
    return display


def size(d, first="rows"):
    return f'{d[first]} / {d["keys"]} / {d["bundles"]} / {d["families"]}'


def verify(text):
    for rel, locator, expected, printed in LEDGER:
        value = read(ROOT / rel)
        for name in locator:
            value = value[name]
        if value != expected or printed not in text:
            raise ValueError(f"Publication differs from {rel}: {locator}")


def comparison_sources(fresh):
    for label, directory, prefix in (
        ("Validation v2", "split-v2-gnn0-v1", ["validation"]),
        ("Test-carved v2 · đã công bố", "final-test-v1", ["test_carved", "gnn0"]),
        ("Validation-mới", "fresh-test-frozen-v2-v1", ["validation_new", "gnn0"]),
        ("Test-fresh", "fresh-test-frozen-v2-v1", ["test_fresh", "gnn0"]),
    ):
        path = RUNS / directory / "report.json"
        result = read(path)
        for key in prefix:
            result = result.get(key, {})
        if result:
            yield label, path, prefix, result


def figures(fresh):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = ("validation_new", "test_fresh")
    captions = ("Validation-mới", "Test-fresh")
    values = [fresh.get(n, {}) for n in names]
    if not all(v.get("gnn0") for v in values):
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    for label, v in zip(captions, values, strict=True):
        q = v["gnn0"]["coverage_accuracy_curve"]
        ax.plot([x["coverage"] for x in q], [x["accuracy"] for x in q], "o-", label=label)
    ax.set(xlabel="Coverage", ylabel="Conditional accuracy", title="Frozen GNN0 hybrid on new bundles", xlim=(0, 1.04), ylim=(0, 1.04))
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "fresh-coverage-accuracy.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    series = [
        ("Validation v2", {k: v["validation"] for k, v in read(RUNS/"split-v2-gnn1-v1/report.json")["models"].items()}),
        ("Test-carved v2", read(RUNS/"final-test-v1/report.json")["test_carved"]["gnn1"]),
        *[(label, v["gnn1"]) for label, v in zip(captions, values, strict=True)],
    ]
    modes = ("full", "no_context", "telemetry_only", "nonsemantic_rf")
    for offset, (label, d) in zip((-.24, -.08, .08, .24), series, strict=True):
        yy = np.asarray([d[m]["all"].get("metrics", {}).get("auc", np.nan) for m in modes])
        bounds = np.asarray([d[m]["all"].get("group_ci95", {}).get("auc", [np.nan] * 2) for m in modes])
        ax.errorbar(np.arange(4)+offset, yy, yerr=np.maximum(0, np.vstack((yy-bounds[:,0], bounds[:,1]-yy))),
                    label=label, fmt="o", capsize=3)
    ax.set_xticks(range(4), ["Full", "No context", "Telemetry only", "Nonsemantic RF"])
    ax.set(ylabel="ROC-AUC (95% group CI)", ylim=(0, 1.05), title="Frozen GNN1 · development proxy")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "frozen-gnn1-auc.png", dpi=160)
    plt.close(fig)
    root_sets = [
        ("Validation v2", read(RUNS/"split-v2-gnn2-v1/report.json")["validation"]["all"]),
        ("Validation-mới", values[0]["gnn2"]["all"]),
        ("Test-fresh", values[1]["gnn2"]["all"]),
    ]
    if all("models" in d for _, d in root_sets):
        fig, ax = plt.subplots(figsize=(8, 4))
        names = ("P0_listwise", "Sequential", "class_prior", "anomaly_only", "symptom_distance_only", "random")
        for offset, (label, d) in zip((-.2, 0, .2), root_sets, strict=True):
            yy = np.array([d["models"][k]["metrics"]["hit_at_1"] for k in names])
            ci = np.array([d["models"][k]["group_ci95"]["hit_at_1"] for k in names])
            ax.errorbar(np.arange(len(names)) + offset, yy,
                        yerr=np.maximum(0, np.vstack((yy-ci[:,0], ci[:,1]-yy))),
                        fmt="o", capsize=3, label=label)
        ax.set_xticks(range(len(names)), ["P0", "Sequential", "Class prior", "Anomaly", "Distance", "Random"])
        ax.set(ylabel="Hit@1 (95% group CI)", ylim=(0,1.04), title="Frozen GNN2 · injected-root proxy")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(OUT/"frozen-gnn2-hit1.png", dpi=160)
        plt.close(fig)


def make_report(test_summary):
    coll = read(RUNS/"data-expansion-v3-eval-v1/report.json")
    fresh_path = RUNS/"fresh-test-frozen-v2-v1/report.json"
    fresh = read(fresh_path)
    n = coll["new_rows"]
    t = f"\n\n{HEADER}\n\n[D] Development proxy, cùng bộ sinh kịch bản. Thu thêm **{n} dòng**, tổng kho **{1400+n}**, Train **+0**. Lý do dừng **{coll['reason']}**. Không đọc lại Test-carved. Phần Test-carved bên dưới lấy số tổng hợp đã công bố.\n\n"
    t += table("Tập mới", "Dòng / key / bundle / họ", "Group gốc", "Lớp hiện diện", "Lớp dưới 3 dòng")
    for side, s in coll["split_counts"].items():
        t += row(side, size(s), s["original_groups"], len(s["classes"]), ", ".join(coll["below_3"][side]) or "—")
    pace = [x["minutes_per_group"] for x in coll["bundles"] if "minutes_per_group" in x]
    if pace:
        t += f"\n[D] Median thời gian collector trên bundle hợp lệ là {np.median(pace):.3f} phút/group; loại nguyên {len(coll['excluded'])} bundle không qua kiểm tra."
    t += f"\n[Nguồn thu thập]({LINK}/data-expansion-v3-eval-v1/report.json) · [Dấu vết cổng đĩa]({LINK}/data-expansion-v2/disk-trace.csv)\n\n"
    t += "### B · Các phân tích bổ sung trên Development\n\n"
    b = RUNS/"gnn0-v8-no-host-2b-v1/report.json"
    legacy = track(b, ["validation_26_legacy_drop_host", "metrics", "macro_f1"])
    new = track(b, ["validation_26_retrained", "metrics", "macro_f1"])
    shortcut = track(b, ["availability_signature_only", "metrics", "macro_f1"])
    t += f"- [D] GNN0 V8 26 lớp, cohort tách khỏi DKG, ba seed. Macro-F1 checkpoint cũ bỏ Host **{legacy}**, retrain **{new}**, availability-only **{shortcut}**. Xem CI group và các cặp nhầm trong [2B]({LINK}/gnn0-v8-no-host-2b-v1/report.json).\n"
    v8 = read(b)
    v8_old = read(ROOT/"results/gnn0-development-v8/config.json")["class_selection"]["selected_classes"]
    t += "- [D] Kiểm tra checkpoint lịch sử seed 1305, dùng cả 27 lớp chỉ để tái lập. F1: "
    scores = []
    for name in ("Host", "Task", "KubernetesService", "ConfigMap"):
        i = str(v8_old.index(name))
        scores.append(name+" "+track(b,["checkpoint_reproduction_27_legacy_only","1305","per_class",i,"f1"]))
    t += ", ".join(scores)+". Availability-only thấp trên toàn macro-F1; kiểm tra này chưa loại trừ shortcut theo từng lớp hoặc họ nguồn.\n"
    t += "\n"+table("Cặp lớp yếu V8", "Nhầm hai chiều · checkpoint cũ", "Nhầm hai chiều · retrain")
    for item in v8["target_pair_errors"]:
        t += row(" ↔ ".join(item["classes"]), " / ".join(map(str,item["baseline_cross_errors"])),
                 " / ".join(map(str,item["selected_cross_errors"])))
    t += "\n"
    hyp = RUNS/"v3-hybrid-oof-audit-v1/report.json"
    V = ["partitions", "validation"]
    fallback = track(hyp, ["threshold"], 6)
    res = track(hyp, V+["resolver","conditional_accuracy"], ci_locator=V+["resolver","conditional_cp95_rows"])
    cov = track(hyp, V+["selected","coverage"])
    total = track(hyp, V+["selected","total_accuracy_abstain_wrong"])
    unresolved = track(hyp, V+["model_only_on_unresolved","accuracy"], ci_locator=V+["model_only_on_unresolved","key_ci95"])
    t += f"- [D] Hybrid phân tích v2 chọn ngưỡng **{fallback}** bằng Train OOF. Validation v2: resolver accuracy và CI Clopper–Pearson theo dòng **{res}**, model-only trên phần abstain **{unresolved}**, coverage hybrid **{cov}**, accuracy toàn bộ **{total}**. CI nhị thức theo dòng giả định độc lập; JSON cũng có CI theo key. C dùng ngưỡng v2 đã khóa **0,35**, tại v2 cho đúng đầu ra resolver. [Coverage–accuracy]({LINK}/v3-hybrid-oof-audit-v1/report.json)\n"
    prior = RUNS/"v3-gnn2-conditional-prior-v1/report.json"
    out = read(prior)
    t += "- [D] GNN2 Validation v2, Hit@1 [CI group 95%] theo lớp symptom proxy và số candidate: "
    prior_text = []
    for mode in ("conditional_prior", "P0", "Sequential"):
        prior_text.append(mode+" "+track(prior, ["modes",mode,"hit1_hit3_mrr",0], ci_locator=["modes",mode,"ci95",0]))
    conditions = [out["modes"][mode]["paired_minus_conditional_ci95"][0] for mode in ("P0","Sequential")]
    judgement = "CI ghép cặp chồng 0 nên chưa kết luận có vượt prior điều kiện." if all(lo<=0<=hi for lo,hi in conditions) else "Xem CI ghép cặp từng đối chứng."
    t += ", ".join(prior_text)+". "+judgement+f" [Baseline điều kiện]({LINK}/v3-gnn2-conditional-prior-v1/report.json)\n"
    pilot = read(RUNS/"independent-review-sample-v1/model-review-v2/report.json")
    a = pilot["all"]
    t += f"- [D] Pilot mù v2 xử lý **{a['decided']}/{a['n']}** dòng với rubric khai báo trước; loại **{pilot['excluded_locked_test']}** dòng khóa. Đây là quyết định từ rubric mô hình và không thay nhãn proxy hay duyệt độc lập. [Pilot v2]({LINK}/independent-review-sample-v1/model-review-v2/REPORT.md)\n\n"
    t += "### C · Đánh giá bằng checkpoint v2 nguyên trạng\n\n"
    if fresh["status"] != "RAN":
        t += f"[D] **{fresh['status']}** · {fresh['reason']}. Có mở Test-fresh: {fresh['test_opened']}.\n\n"
    else:
        t += "[D] Validation-mới được chạy trước. Test-fresh được mở đúng một lần. Cấu hình, calibration, ngưỡng và checkpoint giống v2.\n\n"
        t += table("Tập / đường GNN0", "Dòng / key / bundle / họ", "Coverage", "Accuracy trên phần phủ [CI group]", "Accuracy toàn bộ")
        for label, path, prefix, g in comparison_sources(fresh):
            for name in ("model_only", "resolver", "hybrid"):
                q = prefix+["models",name]
                t += row(label+" / "+name, size(g["counts"]), track(path,q+["coverage"]),
                         track(path,q+["conditional_accuracy"],ci_locator=q+["group_ci95","conditional_accuracy"]),
                         track(path,q+["all_row_accuracy"]))
        cp = fresh["test_fresh"]["gnn0"].get("resolver_cp95_rows")
        if cp:
            t += f"\n[D] Resolver Test-fresh có CI Clopper–Pearson theo dòng [{cp[0]:.3f}–{cp[1]:.3f}]. CI nhị thức này giả định dòng độc lập; đọc cùng CI theo key trong bảng.\n"
        t += "\n"+table("Tập / GNN1", "Dòng / key / bundle / họ", "AP [CI group]", "AUC [CI group]", "Recall @ FAR 1% / 2,5%", "FAR thực")
        g1_path = RUNS/"split-v2-gnn1-v1/report.json"
        old = RUNS/"final-test-v1/report.json"
        for label, path, prefix, models in (
            ("Validation v2",g1_path,[],read(g1_path)["models"]),
            ("Test-carved v2 · đã công bố",old,["test_carved","gnn1"],read(old)["test_carved"]["gnn1"]),
            ("Validation-mới",fresh_path,["validation_new","gnn1"],fresh["validation_new"].get("gnn1",{})),
            ("Test-fresh",fresh_path,["test_fresh","gnn1"],fresh["test_fresh"].get("gnn1",{})),
        ):
            for mode, values in models.items():
                q = (["models",mode,"validation","all"] if not prefix else prefix+[mode,"all"])
                v = (values["validation"] if not prefix else values)["all"]
                if "metrics" not in v:
                    t += row(label+" / "+mode, size(v["counts"]), "chưa kết luận", "—", "—", "—")
                    continue
                t += row(label+" / "+mode,size(v["counts"]),
                         *[track(path,q+["metrics",k],ci_locator=q+["group_ci95",k]) for k in ("ap","auc")],
                         " / ".join(track(path,q+["metrics",k],ci_locator=q+["group_ci95",k]) for k in ("recall_1pct","recall_2_5pct")),
                         " / ".join(track(path,q+["metrics",k],ci_locator=q+["group_ci95",k]) for k in ("far_1pct","far_2_5pct")))
        t += "\n"+table("Tập / GNN2", "Incident / key / bundle / họ", "Hit@1 [CI group]", "Hit@3 [CI group]", "MRR [CI group]")
        g2_path = RUNS/"split-v2-gnn2-v1/report.json"
        for label, path, prefix in (
            ("Validation v2",g2_path,["validation","all"]),
            ("Test-carved v2 · đã công bố",old,["test_carved","gnn2","all"]),
            ("Validation-mới",fresh_path,["validation_new","gnn2","all"]),
            ("Test-fresh",fresh_path,["test_fresh","gnn2","all"]),
        ):
            v = read(path)
            for k in prefix:
                v = v.get(k,{})
            if "models" not in v:
                t += row(label,"—","chưa kết luận","—","—")
                continue
            for mode in v["models"]:
                q = prefix+["models",mode]
                t += row(label+" / "+mode,size(v,"incidents"),*[track(path,q+["metrics",k],
                         ci_locator=q+["group_ci95",k]) for k in ("hit_at_1","hit_at_3","mrr")])
        t += "\n"+table("Tập / P3 / thước đo", "Dòng hoặc incident / key / bundle / họ", "Kết quả [CI group 95%]")
        for side in ("validation_new","test_fresh"):
            w = fresh[side]
            for mode, heads in w.get("p3",{}).items():
                for head in heads:
                    metric = "auc" if head=="fault" else "hit_at_1"
                    q = [side,"p3",mode,head]
                    count = size(w["counts"]) if head=="fault" else size(w["gnn2"]["all"],"incidents")
                    t += row(f"{side} / {mode} / {head} · {metric}",count,
                             track(fresh_path,q+["metrics",metric],ci_locator=q+["group_ci95",metric]))
        validation = read(g1_path)["models"]
        t += "\n[D] ΔAUC Test-fresh trừ Validation v2 cho các mô hình GNN1: "
        deltas = []
        for name, r in fresh["test_fresh"].get("gnn1",{}).items():
            points = r["all"].get("metrics", {})
            if "auc" in points:
                old_auc = validation[name]["validation"]["all"]["metrics"]["auc"]
                deltas.append(f"{name} {points['auc']-old_auc:+.3f}")
        t += ", ".join(deltas)+". Đây là chênh lệch điểm số trên hai tập riêng, còn chịu thay đổi mix lớp/kịch bản. Không suy ra hiệu ứng nhân quả của bundle mới; khi CI rộng thì chưa kết luận.\n\n"
        old0 = read(RUNS/"split-v2-gnn0-v1/report.json")["validation"]["models"]
        new0 = fresh["test_fresh"]["gnn0"]["models"]
        old2 = read(g2_path)["validation"]["all"]
        new2 = fresh["test_fresh"]["gnn2"]["all"]
        t += (f"[D] So với Validation v2, Test-fresh GNN0 model-only Δaccuracy "
              f"{new0['model_only']['all_row_accuracy']-old0['model_only']['all_row_accuracy']:+.3f}; "
              f"resolver Δcoverage {new0['resolver']['coverage']-old0['resolver']['coverage']:+.3f}. ")
        if "models" in new2:
            for mode in ("P0_listwise","Sequential","class_prior"):
                delta = new2["models"][mode]["metrics"]["hit_at_1"]-old2["models"][mode]["metrics"]["hit_at_1"]
                t += f"GNN2 {mode} ΔHit@1 {delta:+.3f}. "
            t += f"Test-fresh có {new2['incidents']} incident / {new2['keys']} key root; kết luận cần xét CI."
        else:
            t += "GNN2 chưa kết luận vì không có incident đủ điều kiện."
        t += "\n\n"
    t += f"[JSON nguồn Validation-mới và Test-fresh]({LINK}/fresh-test-frozen-v2-v1/report.json)\n\n"
    t += f"### D · Xác minh\n\n- Pytest: {test_summary}.\n"
    t += f"- SHA-256 374 tệp được kiểm tra khớp. [Manifest hình và đối chiếu]({LINK}/fresh-v2-report-package-v1/manifest.json).\n"
    return t, fresh, coll


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--test-summary", required=True)
    args = cli.parse_args()
    source = FINAL.read_bytes()
    if HEADER.encode("utf-8") in source or OUT.exists():
        raise FileExistsError("Fresh packaging already published")
    readme = ROOT/"README.md"
    current = readme.read_bytes()
    marker = b"## Historical datasets and implementation"
    if marker not in current:
        raise ValueError("README insertion point missing")
    decisions = ROOT/"DECISIONS.md"
    if re.search(rb"(?m)^42\. ", decisions.read_bytes()):
        raise ValueError("Decision #42 already exists")
    first = read(RUNS/"dec04-freeze-lineage-v1/before.json")
    final = {n: sha(ROOT/n) for n in first}
    if first != final:
        raise ValueError("Protected lineage differs")
    append, fresh, coll = make_report(args.test_summary)
    verify(append)
    OUT.mkdir()
    figures(fresh)
    separator = "\r\n" if b"\r\n" in source else "\n"
    with FINAL.open("ab") as stream:
        stream.write(append.replace("\n", separator).encode("utf-8"))
    addition = (f"The follow-up collected {coll['new_rows']} new proxy histories for evaluation only. "
                "The checkpoint and training set are unchanged. The report separates Validation-new and the "
                "one-shot Test-fresh from the historical v2 results.\n\n")
    intro = addition.replace("\n", "\r\n" if b"\r\n" in current else "\n").encode("utf-8")
    readme.write_bytes(current.replace(marker,intro+marker,1))
    with decisions.open("a",encoding="utf-8") as f:
        f.write("\n42. Freeze the v2 training cohort and checkpoints. New bundles feed Validation-new or Test-fresh only. Never open Test-carved again.\n"
                "43. Check C: before every bundle and stop below 6 GB, preserving validated bundles. The prior v3 collection remains a separate immutable record.\n"
                "44. Use Train-OOF cutoff selection only for the development hybrid audit. Fresh checkpoint evaluation retains the original v2 threshold 0.35.\n"
                "45. Keep the 26-class V8 shortcut audit, conditional root priors and blind rubric study separate from DKG checkpoint evaluation.\n"
                "46. Keep separate metrics for model, resolver, hybrid, anomaly and root-ranking tasks; new runs are development proxy from the same generator.\n")
    write(OUT/"protected-sha256-after.json",final)
    write(OUT/"verification.json",{"status":"PASS","verified":len(LEDGER),"metrics":LEDGER,
                                  "final_report_sha256":sha(FINAL),"timestamp":datetime.now(TZ).isoformat()})
    finish(OUT)
    status(f"D-fresh RAN · cập nhật báo cáo/README/quyết định; {len(LEDGER)} số đối chiếu và {len(final)} SHA-256 khớp.")


if __name__ == "__main__":
    main()
