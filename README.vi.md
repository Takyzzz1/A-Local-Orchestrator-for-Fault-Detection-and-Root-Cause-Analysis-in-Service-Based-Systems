[English](README.md) | Tiếng Việt

# LogRCA

**Workbench cục bộ, chỉ đọc, hỗ trợ phát hiện lỗi và phân tích nguyên nhân gốc trong hệ thống microservice.** Công cụ nhận snapshot sự cố, telemetry và topology, xếp hạng nguyên nhân kèm bằng chứng, đồng thời có thể từ chối kết luận khi dữ liệu đầu vào thiếu.

![Kiến trúc LogRCA](docs/images/architecture.png)

## Kết quả đã báo cáo

| Tập đánh giá | Kết quả P1 | Phạm vi |
|---|---:|---|
| RCAEval phát triển, giữ lại fault type | Hit@1 0.8607 | 11 fold |
| RCAEval phát triển, giữ lại hệ thống | Hit@1 0.8814 | 3 fold |
| GAIA MicroSS holdout ngoài | Hit@1 19,63%; Hit@3 48,81% | 963 ca |
| Hotel v4.1 | Hit@1 3/7; Hit@3 6/7; MRR 0,671 | 7 ca hợp lệ, mẫu mô tả nhỏ |

Kết quả trên hệ thống mới thấp hơn đáng kể so với dữ liệu phát triển. Xem [bảng và nguồn kết quả](docs/results.md).

## Cài và chạy

Cần Python 3.11. Trong PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[app]"
$env:PYTHONPATH = 'src;scripts'
python -m uvicorn logrca.api:app --host 127.0.0.1 --port 8816
```

Mở <http://127.0.0.1:8816/v3/>. Snapshot ví dụ nằm trong `demo/`.

Kiểm tra FREEZE và chạy test sản phẩm:

```powershell
python scripts/verify_freeze.py
python -m pytest src/logrca/tests -q --import-mode=importlib -p no:cacheprovider -m "not requires_sealed_bundle"
```

31 kiểm thử sản phẩm đạt; 4 kiểm thử xác minh A4 cần bộ đánh giá niêm phong chưa được công bố. CI chạy `pytest -m "not requires_sealed_bundle"`. Mô hình Qwen là tùy chọn; không đưa trọng số mô hình vào repo.

## Giới hạn

- Kết quả giảm trên hệ thống mới.
- Đồ thị dịch vụ có thể thưa hoặc thiếu.
- Log thô chưa phải tín hiệu học chính trong mô hình xếp hạng đã khóa.
- Holdout ngoài còn nhỏ, đặc biệt Hotel chỉ có bảy ca hợp lệ.
- Bộ thu thập dữ liệu mới ở mức prototype, chưa tạo kết quả thu chính thức.

Tác giả: Trương Anh Kỳ, FPT University. Người hướng dẫn: TS. Trần Thanh Trúc và TS. Nguyễn Sĩ Thìn. Trích dẫn và license xem [CITATION.cff](CITATION.cff) và [LICENSE](LICENSE).
[![CI](https://github.com/Takyzzz1/A-Local-Orchestrator-for-Fault-Detection-and-Root-Cause-Analysis-in-Service-Based-Systems/actions/workflows/ci.yml/badge.svg)](https://github.com/Takyzzz1/A-Local-Orchestrator-for-Fault-Detection-and-Root-Cause-Analysis-in-Service-Based-Systems/actions/workflows/ci.yml)

