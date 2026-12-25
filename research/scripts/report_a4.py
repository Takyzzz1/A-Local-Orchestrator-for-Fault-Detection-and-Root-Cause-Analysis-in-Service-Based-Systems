"""Render A4 development results from the final grouped out-of-fold scores."""

import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]/"runs/rebuild/phase4x"
METRICS = {"root":("Hit@1","MRR"),"impact":("AP","AP_lift"),"fault":("ROC_AUC",)}
LABELS = {"root":"GNN2 · Hit@1 / MRR","impact":"GNN-P · AP / lift","fault":"GNN1 · ROC AUC"}


def formatted(point, task):
    return " / ".join(f"{point[name]:.3f}" for name in METRICS[task])


def interval(ci, task):
    return " / ".join(f"[{ci[k][0]:.3f}, {ci[k][1]:.3f}]" for k in METRICS[task])


def make_report(content):
    lines = [
        "# A4 · development hợp nhất v4 + v5","",
        "A4 khóa trước huấn luyện. LOFO trên 168 incident thuộc năm họ, đạt cổng ≥ 4 họ. "
        "Một cấu hình GATv2 cố định, ba seed 1305–1307. Cạnh tier-A từ spec/collector. Kiến trúc và ngân sách encoder giống nhau giữa các phương pháp. "
        "CI 95% lấy mẫu ghép cặp theo họ với 2.000 lần lấy mẫu. CI theo tầng chỉ có ba cụm v4 hoặc hai cụm v5.",
        "",
        "GNN0 **NOT RUN** vì các node đều là Pod. GNN3 **NOT RUN** vì thiếu nhãn kết quả hành động. "
        "Mốc 0,88 của thầy áp dụng cho chuỗi bốn tầng trong đăng ký gốc. Chuỗi A4 có ba tầng trên cùng incident, "
        "đạt khi fault logit ≥ 0 ở pha fault, root duy nhất đứng đầu đúng và AP impact theo incident > 0,50. "
        "Root vào đầu impact là dự đoán GNN2. Dự đoán root để huấn luyện impact lấy từ cross-fit theo họ.",
        "",
        "SHA-256 A4 `"+content["a4_sha256"]+"`.",
        "",
        "P3 vòng 1 có lỗi chỉ số pha ở MLP. Điểm fault vòng 1 bị loại khỏi diễn giải. Vòng 2 dùng cùng MLP "
        "và cùng một đầu ra fault cho từng pha, chỉ nhận logit của pha đó. Các thiết lập khác giữ nguyên. "
        "[Số vòng 1 giữ để truy vết](A4_R1/dev_metrics.json).",
        "",
        "Trên v5, root có cạnh vượt bỏ cạnh và xáo cạnh. Impact vượt BFS dùng cùng root dự đoán, "
        "nhưng CI chênh lệch AP so với bỏ cạnh bắt đầu từ 0. Fault độc lập thấp hơn luật probe đơn. "
        "Chuỗi đạt 48/60 trên v5 và 108/108 trên v4. Luật đơn ghép đạt 4/60 trên v5 và 108/108 trên v4. "
        "P2 có root Hit@1 gộp cao nhất và P3 có impact AP gộp cao nhất, nhưng CI so với P0 chứa 0.",
    ]
    for tier, scope in content["strata"].items():
        lines += ["",f"## {tier} · {scope['rows']} incident · {len(scope['families'])} họ","",
                  "### Các tool và đối chứng","",
                  "| Tool | GATv2 có cạnh | Luật tầm thường | Đối chứng bỏ/xáo cạnh | CI có cạnh − bỏ cạnh | CI có cạnh − xáo cạnh | Tham chiếu khác |",
                  "| --- | ---: | ---: | ---: | --- | --- | --- |"]
        for task,data in scope["tasks"].items():
            v,c = data["point"],data["paired_ci95"]
            p = lambda k: formatted(v[k],task)
            trivial = p("trivial")
            if task=="root":
                refs = "prior "+p("conditional_prior")+" · ngẫu nhiên 0.333 / 0.611"
            elif task=="impact":
                refs = ("mức nền "+p("prevalence")+" · BFS với root dự đoán "+p("BFS_predicted_root")+
                        " · BFS oracle "+p("BFS_oracle_diagnostic"))
            else:
                refs = "—"
            lines.append(f"| {LABELS[task]} | {p('cascade.graph')} | {trivial} | "
                         f"{p('cascade.edge_free')} ∥ {p('cascade.shuffled')} | "
                         f"{interval(c['cascade.graph minus cascade.edge_free'],task)} | "
                         f"{interval(c['cascade.graph minus cascade.shuffled'],task)} | {refs} |")
        lines += ["","Luật root khớp tập láng giềng suy giảm. Luật impact đánh dấu tất cả node đi tới được từ root dự đoán. "
                  "Luật fault kích hoạt khi có probe hạ lưu suy giảm. Xem JSON cho CI với prior, BFS và luật đơn.",
                  "","### P0 Independent, P2 Joint, P3 Late Fusion","",
                  "| Tool | Phương pháp | Có cạnh | Luật tầm thường | Đối chứng bỏ/xáo cạnh | CI có cạnh − bỏ/xáo cạnh | CI P0 − phương pháp |",
                  "| --- | --- | ---: | ---: | ---: | --- | --- |"]
        for task,data in scope["tasks"].items():
            v,c=data["point"],data["paired_ci95"]
            for method in ("P0","P2","P3"):
                diff = interval(c[f"P0.graph minus {method}.graph"],task) if method!="P0" else "—"
                trivial = "trivial_composed" if task=="impact" else "trivial"
                controls = " ∥ ".join(formatted(v[f"{method}.{m}"],task) for m in ("edge_free","shuffled"))
                cis = " ∥ ".join(interval(c[f"{method}.graph minus {method}.{m}"],task) for m in ("edge_free","shuffled"))
                lines.append(f"| {LABELS[task]} | {method} | {formatted(v[method+'.graph'],task)} | "
                             f"{formatted(v[trivial],task)} | {controls} | {cis} | {diff} |")
        ch = scope["chain"]
        v,c = ch["point"],ch["paired_ci95"]
        lines += ["","### Chuỗi ba tầng","",
                  "| Bước | Có cạnh | Luật tầm thường | Đối chứng bỏ/xáo cạnh |",
                  "| --- | ---: | ---: | ---: |"]
        step=[("Phát hiện fault","fault_detected"),("Báo sai ở pha normal","false_alerts"),("Root Hit@1","root_correct"),
              ("Impact AP > 0,50","impact_pass"),("Fault và root cùng đạt","fault_and_root"),("Cả ba đạt","all_three")]
        for label,key in step:
            q = lambda name: str(v[name][key])+"/"+str(v[name]["n"])
            lines.append(f"| {label} | {q('graph')} | {q('trivial')} | {q('edge_free')} ∥ {q('shuffled')} |")
        ci = " · ".join(f"{name} [{val[0]:.3f}, {val[1]:.3f}]" for name,val in c.items())
        lines += ["","CI tỷ lệ cả ba tầng, có cạnh trừ đối chứng tương ứng · "+ci+".",
                  "Tỷ lệ root đúng trong số đã phát hiện fault và tỷ lệ impact đạt trong số qua hai tầng đầu có trong JSON."]
    lines.extend(["","## T3 · lịch 14:30 giờ Việt Nam","",
                  "Đã refit A4 trên toàn bộ 168 incident dev và xác minh checksum ba nhóm checkpoint. "
                  "Lịch T3 đóng băng cấu hình, sau đó mở 26R → 26R2 → v4 → v5. Holdout v3 chỉ mở sau nếu đạt cổng riêng. "
                  "Holdout v5 chỉ có một họ, nên không ước lượng CI theo họ trên phân vùng này.",
                  "",
                  "[Kết quả đầy đủ, từng tầng độ khó và CI](A4/dev_metrics.json) · [Manifest refit](A4/refit.json)",""])
    return "\n".join(lines)


if __name__=="__main__":
    report = json.loads((BASE/"A4/dev_metrics.json").read_bytes())
    (BASE/"A4_REPORT.md").write_bytes(make_report(report).encode())
