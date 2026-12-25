"""Render a report from the checksum-verified results without refitting any model."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import time

import psutil

OUT = Path("experiments/logrca-prompt-p-gru")
AXES = {"fault_type": "Giữ riêng loại lỗi", "system": "Giữ riêng hệ thống"}
METRICS = {
    "root": {"primary": "T2 Hit@1", "hit3": "T2 Hit@3", "mrr": "T2 MRR"},
    "fault": {"primary": "T1 AUC", "both_correct": "T1 đúng cả hai cửa sổ"},
    "impact": {"ap_pair": "TP AP theo cặp dịch vụ–horizon"},
}


def read(filename):
    path = OUT / filename
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != path.with_suffix(".sha256").read_text().strip():
        raise ValueError(f"SHA-256 mismatch: {filename}")
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def value(x):
    return f"{x:.4f}".replace(".", ",")


def ci(items):
    if items is None:
        return "—"
    d, lo, hi = items
    return f"{value(d)} [{value(lo)}; {value(hi)}]"


def table(result, only_hit=False):
    lines = ["| Nhiệm vụ · trục | Nhánh | Điểm | SD giữa seed | Hiệu so A0 [CI 95%] |",
             "| --- | --- | ---: | ---: | ---: |"]
    for key, data in result["summary"].items():
        task, axis = key.split("/")
        for metric, branches in data["metrics"].items():
            if only_hit and (task, metric) != ("root", "primary"):
                continue
            for name in ("A0", "A1", "A2", "A3", "A4"):
                r = branches[name]
                lines.append(f"| {METRICS[task][metric]} · {AXES[axis]} | {name} | {value(r['mean'])} | "
                             f"{value(r['sd'])} | {ci(r['delta']) if name != 'A0' else '—'} |")
            lines.append(f"| {METRICS[task][metric]} · {AXES[axis]} | A2 − A3 | — | — | {ci(branches['A2−A3'])} |")
    return chr(10).join(lines)


def conclusion(data):
    passes = data["passes"]
    if passes["A2"]:
        result = "A2 vượt A0 trên cả hai trục theo tiêu chí đã đăng ký."
    else:
        result = "Chưa thấy lợi ích rõ ràng của GRU cho xếp hạng nguyên nhân gốc theo tiêu chí đã đăng ký."
    if passes["A1"]:
        result += " Đặc trưng onset A1 vượt A0 trên cả hai trục."
    elif not passes["A2"]:
        result += " A1 cũng chưa vượt A0 trên cả hai trục."
    if data["order_effect"]:
        result += " A2 cũng vượt A3 với cận dưới CI dương ở ít nhất một trục, phù hợp với lợi ích từ thứ tự khung."
    else:
        result += " Chưa đủ bằng chứng theo đối chứng xáo khung để quy chênh lệch cho thứ tự thời gian."
    return result


def main():
    data = read("RESULTS.json.gz")
    series = read("SEQUENCES.json.gz")
    collated = []
    for filename in sorted(OUT.glob("P-rcaeval-*.json.gz")):
        r=read(filename.name)
        collated.append(r)
    if len(collated)!=126:
        raise ValueError(f"Unexpected job count: {len(collated)}")
    passed=conclusion(data)
    lines=["# Prompt P · Thông tin thời gian trên RCAEval", "",
           "Development – kiểm định chéo (11 fold loại lỗi, 3 fold hệ thống, 3 seed). "
           "Đây là thí nghiệm thăm dò trên dữ liệu đã dùng để chọn mô hình.", "",
           passed, "",
           f"Có {series['cases']} ca. Mỗi cửa sổ có {series['frames_per_slot']} khung 15 giây. "
           f"Cửa sổ sớm thiếu {series['missing']['early'][0]/series['missing']['early'][1]:.2%} ô kênh–khung.",
           "", table(data), "", "TP tính AP trên cặp dịch vụ–horizon đủ điều kiện. CI ghép cặp "
           "theo fold sau khi lấy trung bình seed, với 10.000 lượt bootstrap. Trục hệ thống có ba fold.", "",
           "## Chi phí mô hình ngoài", "",
           "| Nhiệm vụ · trục | Nhánh | CPU huấn luyện (giây) | Suy luận CPU (ms/cửa sổ) | Tham số |",
           "| --- | --- | ---: | ---: | ---: |"]
    for key, v in data["summary"].items():
        task, axis=key.split("/")
        for b, c in v["costs"].items():
            lo,hi=c["parameters"]
            lines.append(f"| {task} · {AXES[axis]} | {b} | {c['cpu_seconds']:.1f} | {c['inference_ms']:.3f} | {lo}–{hi} |")
    lines.extend(["", "Chi phí bảng trên chỉ tính các mô hình của tập đánh giá ngoài. "
                  "Chi phí tìm cấu hình và huấn luyện OOF thuộc thời gian toàn chiến dịch.", "",
                  "## Thử nghiệm phụ với P1", "",
                  f"Nhánh được chọn theo Hit@1 trên trục loại lỗi: **{data['p1']['branch']}**.", ""])
    for axis, result in data["p1"]["paired"].items():
        lines.append(f"- {AXES[axis]} · hiệu Hit@1 P1 thay nhánh GATv2 so với P1 hiện tại: {ci(result)}.")
    lines.extend(["", "FREEZE v1 giữ nguyên. Các phương án mới chỉ được xem xét cho FREEZE v2.", ""])
    (OUT/"P_SUMMARY.md").write_text(chr(10).join(lines),encoding="utf-8")
    draft = [
        "# Bản nháp cho đề án · Chưa chèn", "",
        "Để kiểm tra liệu thứ tự bất thường có giúp khoanh vùng dịch vụ nghi gây lỗi, đề án "
        "so sánh mô hình đồ thị hiện tại với hai cách sử dụng cửa sổ quan sát. Cách thứ nhất "
        "ghi lại khung đầu tiên mà độ lệch vượt ngưỡng. Cách thứ hai dùng GRU đọc bốn khung "
        "15 giây của từng dịch vụ. Một đối chứng xáo thứ tự các khung, giữ nguyên các giá trị "
        "và mặt nạ thiếu, giúp phân biệt ảnh hưởng của thứ tự với ảnh hưởng của việc tăng số tham số. "
        "Tất cả phương án dùng cùng cửa sổ, phép chia và seed. " + passed +
        " Nhánh kết hợp được kiểm tra thêm trong P1 với trọng số và mức tin cậy được học "
        "trên phần huấn luyện của từng lượt. Kết quả phản ánh dữ liệu phát triển RCAEval.", "",
        table(data,only_hit=True), "",
        "**Hạn chế và hướng phát triển.** Bốn khung sớm và tỷ lệ thiếu quan sát của RCAEval "
        "giới hạn kết luận về thông tin thời gian. Cần kiểm tra lại trên các sự cố độc lập có chuỗi "
        "quan sát đầy đủ hơn.", "",
    ]
    (OUT/"THESIS_DRAFT.md").write_text(chr(10).join(draft),encoding="utf-8")


def wait_for_results(pid):
    limit = time.monotonic() + 36 * 3600
    stopped = None
    try:
        trainer = psutil.Process(pid)
    except psutil.NoSuchProcess:
        trainer = None
    while time.monotonic() < limit:
        if (OUT/"RESULTS.json.sha256").exists() and (OUT/"RESULTS.json.gz").exists():
            main()
            logfile = OUT/"PYTEST.log"
            if logfile.exists():
                lines = [line for line in logfile.read_text(encoding="utf-16").splitlines()
                         if "passed" in line]
                if lines:
                    with (OUT/"P_SUMMARY.md").open("a",encoding="utf-8") as summary:
                        print(chr(10)+"Kiểm thử: "+lines[-1],file=summary)
            return
        if trainer is None or not trainer.is_running():
            if stopped is None:
                stopped = time.monotonic()
            if time.monotonic() - stopped >= 300:
                count = len(list(OUT.glob("P-rcaeval-*.json.gz")))
                summary = OUT/"P_SUMMARY.md"
                previous = summary.read_text(encoding="utf-8-sig")
                tail = (OUT/"RUNLOG.txt").read_text(encoding="utf-16").splitlines()[-12:]
                updated = previous.replace("**Đang chạy.**","**Tiến trình đã dừng trước khi tổng hợp đủ dữ liệu.**")
                summary.write_text(updated + chr(10).join(
                    ["", f"Đã hoàn tất {count}/126 lượt. Cuối nhật ký:", "", "~~~text", *tail, "~~~", ""]),
                    encoding="utf-8")
                return
        time.sleep(45)
    raise SystemExit("Report worker reached its monitoring limit")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait-pid",type=int)
    args = parser.parse_args()
    if args.wait_pid:
        wait_for_results(args.wait_pid)
    else:
        main()
