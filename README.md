# LogRCA

**LogRCA** là Workbench cục bộ hỗ trợ người vận hành điều tra sự cố trong hệ thống microservice. Công cụ phân tích snapshot JSON, xếp hạng ứng viên nguyên nhân gốc và hiển thị bằng chứng có sẵn. Khi dữ liệu thiếu hoặc độ tin cậy dưới ngưỡng, ứng dụng báo **chưa đủ chắc chắn**. Mọi đề xuất xử lý đều cần người vận hành xác nhận.

| Nhiệm vụ | Cấu hình phát hành |
|---|---|
| Vai trò dịch vụ (T0) | Resolver theo luật |
| Phát hiện lỗi (T1) | P1 |
| Xếp hạng nguyên nhân gốc (T2) | P1 |
| Dự báo ảnh hưởng (TP) | `max_z` sớm |
| Đề xuất kiểm tra (T4) | Playbook hỗ trợ, chỉ đọc |
| Diễn giải (T3) | Chỉ diễn đạt lại bằng chứng có cấu trúc |

## 1. Dữ liệu và huấn luyện

RCAEval gồm **735 ca** trên Online Boutique, Sock Shop và Train Ticket; nguồn gốc là [Zenodo record 14590730](https://zenodo.org/records/14590730). Dữ liệu thô không được phân phối trong repository.

`data/final_v1/` chỉ chứa metadata chia tập: `train.parquet`, `validate.parquet` và `cases_index.parquet`, cùng README và SHA-256. FREEZE v1 có SHA-256:

```text
83105469ace4b8325c0bab8afb8393abc4b985440e68d042207c47a94529c2f5
```

Các lệnh trong mã nguồn:

```powershell
python scripts/export_final_v1.py
python scripts/run_prompt_c.py refit
```

Tái lập đầy đủ cần dữ liệu RCAEval gốc và các đầu vào OOF/preregistration của Prompt A–C. Chúng không nằm trong gói phát hành; vì vậy chỉ chạy lệnh `refit` khi đã cung cấp đúng các đầu vào đã khóa.

## 2. Cụm Kubernetes riêng và dữ liệu thử

Thử nghiệm kỹ thuật sử dụng Hotel Reservation trên kind cùng Prometheus, Jaeger 1.41 và Vector → Loki.

| Kiểm tra kỹ thuật không tiêm lỗi | Kết quả |
|---|---:|
| Request | 2.400 |
| Span xuất được | 26.240 |
| Dịch vụ ứng dụng có span | 8/8 |

Trace QC đạt theo metadata đã lưu trong `experiments/logrca-test-k8s/trace-qc-20261212/meta.json`. Cấu hình thu log Vector → Loki được lưu kèm; **chưa có xác nhận hoàn chỉnh về độ phủ log cho một ca pilot hợp lệ**. Không đưa telemetry thô vào repository.

## 3. Tiêm lỗi vào gốc

Kịch bản đăng ký trước dùng `stress-ng` cho CPU/MEM/DISK và `tc netem` cho DELAY/LOSS. Runner đo hiệu lực sau khi tiêm, ghi PID của tiến trình và kiểm tra việc dọn tiến trình/qdisc.

Chiến dịch Hotel dự kiến gồm **5 kiểu lỗi × 5 đích × 2 lần lặp**. Chiến dịch chính thức chưa bắt đầu: các pilot dừng vì cổng hiệu lực tiêm hoặc điều kiện trace chưa đạt. Do đó chưa có ca test hợp lệ và chưa có điểm mô hình từ dữ liệu Hotel.

## 4. Chia train/validate/test

| Tầng | Phép chia | Vai trò |
|---|---|---|
| Outer theo hệ thống | 3 fold | Đánh giá giữ riêng một hệ thống |
| Outer theo loại lỗi | 11 fold | Đánh giá giữ riêng một loại lỗi |
| Nested fit và cross-fit | Theo provenance đã lưu | Học trọng số, hiệu chỉnh và ngưỡng trên phần fit; validation outer chỉ dùng để chấm |

Trong `data/final_v1/`, mỗi ca thuộc validation outer đúng một lần trên mỗi trục. Cả 735 ca RCAEval đã được dùng cho development. Danh mục từng được gọi là holdout trùng **735/735 ID**, nên **chưa có tập kiểm tra độc lập**. Hotel/Social Network là hướng thu dữ liệu riêng trong tương lai, chưa phải tập test đã hoàn thành.

## Chạy Workbench

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:PYTHONPATH = 'src'
python -m uvicorn logrca.api:app --host 127.0.0.1 --port 8816
```

Mở <http://127.0.0.1:8816/v3/>. Các snapshot trong `demo/` chỉ minh họa cách dùng giao diện, không phải dữ liệu benchmark hay kết quả đánh giá.

## Kiểm thử

```powershell
$env:PYTHONPATH = 'src;scripts'
python -m pytest -q
```

Trong gói phát hành hiện tại, pytest dừng ở bước thu thập với **16 lỗi import** vì các script audit/nghiên cứu phụ không được đưa vào allowlist. Đây không phải kết quả “toàn bộ test đạt”; cần checkout phát triển đầy đủ cùng các đầu vào tương ứng để chạy cả suite.

## Giấy phép

Mã nguồn LogRCA phát hành theo MIT. Không tái phân phối RCAEval hoặc các bộ dữ liệu bên ngoài; xem [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
