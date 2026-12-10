# A Local Orchestrator for Fault Detection and Root Cause Analysis in Service-Based Systems

**Bộ điều phối cục bộ cho phát hiện lỗi và phân tích nguyên nhân gốc trong hệ thống dựa trên dịch vụ**

Học viên **Trương Anh Kỳ** · Người hướng dẫn **TS. Trần Thanh Trúc**

[Đề án v7 (PDF)](docs/thesis/De_an_thac_si_LogRCA_v7.pdf) · [Bản Word](docs/thesis/De_an_thac_si_LogRCA_v7.docx)

## Mục tiêu và câu hỏi nghiên cứu

Khi một dịch vụ hỏng, làm sao chỉ ra đúng nơi gây lỗi từ bằng chứng vận hành?

- **RQ1 – Lỗi gì, ở đâu?** Có sự cố không, và bắt đầu từ đâu? (T1, T2)
- **RQ2 – Lan tới đâu?** Sự cố ảnh hưởng tới những thành phần nào? (TP)
- **RQ3 – Có dùng được và đáng tin không?** Hệ thống hỗ trợ người vận hành kiểm tra và quyết định xử lý sự cố như thế nào? (T4 và Workbench)

1. **M1** Dựng snapshot theo thời điểm cắt và hiển thị log, span nguồn để đối chiếu.
2. **M2** Phát hiện sự cố và chỉ ra dịch vụ gây lỗi.
3. **M3** Ước lượng các dịch vụ bị ảnh hưởng để ưu tiên theo dõi.
4. **M4** Đề xuất cách xử lý gắn với bằng chứng, để người vận hành xác nhận và quyết định.
5. **M5** Hướng tới độ đúng tối thiểu 70% trên phần trả lời và ghi rõ khi chưa đủ chắc chắn.
6. **M6** Chạy cục bộ, chỉ đọc, giữ dữ liệu vận hành trên máy.

## Chạy Workbench

Từ thư mục gốc, dùng Python 3.11 trong môi trường ảo.

```powershell
python -m pip install -r requirements.txt
$env:PYTHONPATH = 'src;scripts'
python -m uvicorn logrca.api:app --host 127.0.0.1 --port 8816
```

Mở [Workbench](http://127.0.0.1:8816/v3/), chọn **Dữ liệu mới**, tải [checkout-incident-full.json](demo/checkout-incident-full/checkout-incident-full.json) và bấm **Phân tích dữ liệu**. Demo mô phỏng **20 dịch vụ và 21 cạnh gọi** trong sự cố thanh toán, có metric, span và log. [Kịch bản trình diễn](demo/checkout-incident-full/README.md).

![Workbench với đồ thị DKG 2D](docs/workbench_screens/m-dkg-2d.png)

Các ca development phát lại dự đoán đã lưu của fold tương ứng. Với dữ liệu mới, đường suy luận kiểm tra SHA-256 của checkpoint trước khi nạp. Khi thiếu checkpoint hoặc đặc trưng bắt buộc, Workbench hiển thị trạng thái suy giảm hoặc từ chối kèm lý do.

## Chuỗi xử lý

Snapshot theo thời điểm cắt → DKG → **T0 → T1 → T2 → TP → T4 → T3**.

| Công cụ | Cách xử lý | Khi chưa đủ chắc chắn |
| --- | --- | --- |
| T0 · Vai trò dịch vụ | Resolver v2-rule dựa trên tên và metadata manifest | Chưa xác định vai trò |
| T1 · Phát hiện lỗi | P1, T = 0,8834, ngưỡng trả lời γ* = 0,5013 | Từ chối |
| T2 · Xếp hạng nguyên nhân gốc | P1, T = 1,0193, ngưỡng γ* = 0,1751 | Từ chối và đưa tối đa 3 ứng viên |
| TP · Dự báo ảnh hưởng | max_z sớm theo cặp dịch vụ–horizon, T = 0,8767, ngưỡng xác suất 0,5 | Không dự báo ảnh hưởng hoặc từ chối |
| T4 · Đề xuất xử lý | Playbook chung, gợi ý họ lỗi LR ở chế độ thăm dò | Bước kiểm tra an toàn, người vận hành xác nhận |
| T3 · Diễn giải | Qwen2.5-3B cục bộ, kiểm tra nội dung dựa trên JSON bằng chứng | Dùng mẫu cố định |

Tên GNN0, GNN1, GNN2, GNN-P và GNN3 còn xuất hiện trong mã hoặc tư liệu của giai đoạn trước.

## Kết quả trên development – kiểm định chéo

RCAEval v2 có 735 ca development. Điểm được báo riêng theo hai trục, giữ riêng loại lỗi (11 fold) và giữ riêng hệ thống (3 fold). Cột độ đúng tính trên phần đã trả lời.

| Tác vụ | Phương pháp | Giữ riêng loại lỗi · độ đúng / độ phủ | Giữ riêng hệ thống · độ đúng / độ phủ |
| --- | --- | --- | --- |
| T0 · Vai trò | Resolver v2-rule | — | 100% / 58,43% |
| T1 · Phát hiện | P1 | 79,78% / 99,83% | 85,88% / 100% |
| T2 · Gốc lỗi | P1 | 86,30% / 99,83% | 88,31% / 99,55% |
| TP · Ảnh hưởng | max_z sớm | 77,90% / 100% | 79,93% / 86,73% |
| T4a · Họ lỗi, trả lời bắt buộc | LR thăm dò | 74,37% / 100% | 82,82% / 100% |
| T4a · Họ lỗi, trả lời chọn lọc | LR thăm dò | 98,56% / 11,72% | 97,26% / 8,25% |

Nguồn và các đối chứng có trong [Bảng 4.19 của đề án](docs/thesis/De_an_thac_si_LogRCA_v7.pdf) và [kết quả tổng hợp](results/summary/).

**Giới hạn.** Dự án chưa có tập kiểm tra RCAEval độc lập. Các đối chứng trên đồ thị thưa chưa chứng minh được đóng góp riêng của truyền tin. Workbench chưa được xác nhận trên cụm vận hành thực tế. [Giai đoạn thăm dò sandbox](docs/history/sandbox_phase.md).

## Tái lập và kiểm thử

- [Hướng dẫn tải RCAEval](data/README.md).
- [FREEZE v1](experiments/logrca-product-freeze-20261209/FREEZE.json), SHA-256 `83105469ace4b8325c0bab8afb8393abc4b985440e68d042207c47a94529c2f5`.
- [Danh sách fold development](data/rcaeval-dev/SPLITS.json) và [SHA-256](data/rcaeval-dev/SPLITS.json.sha256).

```powershell
$env:PYTHONPATH = 'src;scripts'
python -m pytest -q src tests
```

## Bản đồ thư mục

| Thư mục | Nội dung |
| --- | --- |
| `src/logrca/`, `web/logrca-v3/` | API, suy luận và Workbench |
| `demo/`, `data/` | Demo, hướng dẫn dữ liệu, fold development và fixture phát lại |
| `docs/thesis/`, `docs/thesis_src/` | Đề án v7 và nguồn |
| `docs/reports/`, `docs/history/` | Báo cáo kỹ thuật và tư liệu thăm dò |
| `experiments/`, `results/summary/` | Cấu hình đã khóa, đăng ký trước và kết quả tổng hợp |
| `tests/` | Kiểm thử và fixture hồi quy |

## Trích dẫn

Thông tin trích dẫn có trong [CITATION.cff](CITATION.cff).
