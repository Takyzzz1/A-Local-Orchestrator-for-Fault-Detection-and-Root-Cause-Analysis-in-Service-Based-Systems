[English](README.md) | Tiếng Việt

# A Local Orchestrator for Fault Detection and Root Cause Analysis in Service-Based Systems

**LogRCA là Workbench cục bộ, chỉ đọc, chuyển telemetry sự cố microservice thành các ứng viên lỗi và nguyên nhân gốc có bằng chứng.** Công cụ chạy bằng CPU và có thể từ chối kết luận khi bằng chứng chưa đầy đủ.

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/) [![Giấy phép MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE) [![CI](https://github.com/Takyzzz1/A-Local-Orchestrator-for-Fault-Detection-and-Root-Cause-Analysis-in-Service-Based-Systems/actions/workflows/ci.yml/badge.svg)](https://github.com/Takyzzz1/A-Local-Orchestrator-for-Fault-Detection-and-Root-Cause-Analysis-in-Service-Based-Systems/actions/workflows/ci.yml) [![Bản phát hành v1.2.1](https://img.shields.io/badge/release-v1.2.1-brightgreen)](https://github.com/Takyzzz1/A-Local-Orchestrator-for-Fault-Detection-and-Root-Cause-Analysis-in-Service-Based-Systems/releases/tag/v1.2.1)

![Kiến trúc LogRCA](docs/images/architecture.png)

![Workbench LogRCA với sự cố demo cục bộ](docs/images/workbench.png)

## Mục lục

- [Chức năng](#chức-năng)
- [Cách hoạt động](#cách-hoạt-động)
- [Kết quả](#kết-quả)
- [Bắt đầu nhanh](#bắt-đầu-nhanh)
- [Kiểm thử và toàn vẹn](#kiểm-thử-và-toàn-vẹn)
- [Quy trình thu thập dữ liệu](#quy-trình-thu-thập-dữ-liệu)
- [Cấu trúc kho mã](#cấu-trúc-kho-mã)
- [Giới hạn](#giới-hạn)
- [Trích dẫn và ghi nhận](#trích-dẫn-và-ghi-nhận)
- [Giấy phép](#giấy-phép)

## Chức năng

- Đọc snapshot sự cố gồm metric, log, trace và topology dịch vụ.
- Xếp hạng ứng viên lỗi và nguyên nhân gốc, kèm bằng chứng liên quan.
- Báo rõ khi bằng chứng chưa đủ và có thể từ chối đưa ra chẩn đoán.
- Phân tích cục bộ; luồng xếp hạng đã đóng băng chạy bằng CPU.

## Cách hoạt động

| Giai đoạn | Vai trò |
|---|---|
| T0 | Kiểm tra và chuẩn hóa đầu vào sự cố |
| T1 | Phát hiện tín hiệu lỗi |
| T2 | Xếp hạng ứng viên nguyên nhân gốc |
| TP | Ước lượng dịch vụ bị ảnh hưởng |
| T4 | Giải thích bằng chứng và gợi ý bước kiểm tra |
| T3 | Trình bày kết quả và độ bất định |

Đặc trưng random-walk mô tả ngữ cảnh đồ thị cùng với tín hiệu dịch vụ và telemetry. Các mô hình GATv2, MLP và random forest đóng góp vào pipeline xếp hạng đã đóng băng. P1 kết hợp điểm đã hiệu chuẩn bằng temperature scaling; Workbench hiển thị bằng chứng hỗ trợ và giữ lựa chọn từ chối kết luận khi đầu vào chưa đủ.

## Kết quả

| Đánh giá | P1 | max_z | Phạm vi |
|---|---:|---:|---|
| RCAEval phát triển, giữ lại loại lỗi | Hit@1 0,8607 | chưa báo cáo | 11 fold |
| RCAEval phát triển, giữ lại hệ thống | Hit@1 0,8814 | chưa báo cáo | 3 fold |
| GAIA MicroSS, holdout bên ngoài | Hit@1 19,63%; Hit@3 48,81% | Hit@1 13,91%; Hit@3 chưa báo cáo | 963 ca |
| Hotel v4.1 | Hit@1 3/7; Hit@3 6/7; MRR 0,671 | Hit@1 2/7; Hit@3 6/7; MRR 0,556 | mô tả, n = 7 |
| Pilot thu thập N1–N6 | Hit@1 5/6; Hit@3 6/6 | 4/6; 6/6 (hậu nghiệm) | mô tả, 6 ca lỗi hợp lệ không phải sham |

![Hit@1 xếp hạng nguyên nhân gốc](docs/images/results_hit1.png)

Điểm trên hệ thống bên ngoài thấp hơn kết quả phát triển. Số liệu Hotel và pilot là mô tả trên mẫu nhỏ, không phải ước lượng hiệu năng tổng quát. Xem [kết quả và nguồn](docs/results.md) để biết khoảng tin cậy và giới hạn. Tóm tắt GAIA của max_z chỉ báo cáo Hit@1.

## Bắt đầu nhanh

Khuyến nghị Python 3.11. Tạo môi trường, cài gói `logrca` và chạy Workbench cục bộ:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[app]"
$env:PYTHONPATH = 'src;scripts'
python -m uvicorn logrca.api:app --host 127.0.0.1 --port 8816
```

Mở <http://127.0.0.1:8816/v3/> và nạp snapshot mẫu trong `demo/`. Model Qwen2.5-3B-Instruct Q4_K_M tùy chọn có tại [Hugging Face](https://huggingface.co/bartowski/Qwen2.5-3B-Instruct-GGUF/blob/main/Qwen2.5-3B-Instruct-Q4_K_M.gguf); kiểm tra SHA-256 `9c9f56a391a3abbd5b89d0245bf6106081bcc3173119d4229235dd9d23253f94`. Repo không chứa trọng số model.

## Kiểm thử và toàn vẹn

```powershell
python scripts/verify_freeze.py
python -m pytest src/logrca/tests -q --import-mode=importlib -p no:cacheprovider -m "not requires_sealed_bundle"
python -m pytest collection/kit/tests -q --import-mode=importlib -p no:cacheprovider
```

Bộ test sản phẩm công khai có 31 test pass. Bốn test xác minh A4 cần bundle đánh giá niêm phong chưa được công bố. CI loại marker `requires_sealed_bundle` khỏi lượt chạy test sản phẩm, chạy test collection kit và xác minh đủ 17 hash của FREEZE v1.

## Quy trình thu thập dữ liệu

Kit Compose đã chạy pilot 12 slot. Kết quả mang tính mô tả và thể hiện cả các bước chưa hoàn tất:

| Kiểm tra | Trạng thái | Tóm tắt |
|---|---|---|
| N1: nhãn niêm phong | FAIL | 11 nhãn được niêm phong; một slot dừng trước khi tạo nhãn |
| N2: cổng hiệu lực đo được | PARTIAL | 8 slot đạt cổng, 3 slot không đạt, 1 slot dừng an toàn |
| N3: phát hiện khi chưa biết onset | PARTIAL | Chưa đánh giá replay trực tuyến, độ trễ phát hiện và báo động nhầm trước onset |
| N4: đối chứng sham | PASS | Hai slot sham không có cảnh báo P1 và tập dịch vụ bị ảnh hưởng từ trace rỗng |
| N5: ảnh hưởng theo trace | PARTIAL | Kiểm tra trace tổng hợp mang tính mô tả; xem báo cáo pilot |
| N6: toàn vẹn archive | PASS | Đã xác minh cả 12 archive và chuỗi manifest |

Trong sáu ca lỗi hợp lệ không phải sham, P1 đạt Hit@1 5/6 và Hit@3 6/6. Giá trị `max_z` sẵn có trong snapshot cho kết quả 4/6 và 6/6 sau khi trích hạng hậu nghiệm. Xem [báo cáo pilot](collection/pilot-n1n6/PILOT_REPORT_N1_N6.md), [phương pháp](collection/protocol/METHOD.md) và [danh sách hash archive](collection/pilot-n1n6/ARCHIVE_SHA256.txt).

## Cấu trúc kho mã

| Đường dẫn | Nội dung |
|---|---|
| `src/logrca/` | API Workbench, phân tích, tiền xử lý và suy luận đã đóng băng |
| `scripts/` | Điểm vào sản phẩm và công cụ được test hoặc pipeline đóng băng tham chiếu |
| `research/scripts/` | Thí nghiệm phát triển không cần thiết để chạy Workbench |
| `bench/` | Benchmark độ trễ suy luận và tài nguyên |
| `collection/` | Protocol, kit prototype và báo cáo pilot tổng hợp |
| `docs/` | Quy trình đánh giá, kết quả, tái lập và nguồn gốc dữ liệu |
| `demo/` | Snapshot sự cố mẫu an toàn |
| `experiments/logrca-product-freeze-20261209/` | Cấu hình và checkpoint FREEZE v1 |

Chạy `python scripts/verify_freeze.py` trước khi đánh giá. Repo không phân phối dữ liệu RCAEval thô, nhãn holdout bên ngoài, telemetry hoặc archive pilot, hay trọng số model.

## Giới hạn

- Điểm trên hệ thống bên ngoài thấp hơn đáng kể so với đánh giá phát triển.
- Đồ thị dịch vụ có thể thưa hoặc thiếu cạnh.
- Hotel v4.1 gồm bảy ca hợp lệ và được báo cáo theo hướng mô tả.
- Pilot N1–N6 có sáu ca lỗi hợp lệ không phải sham, chưa chứng minh hiệu năng tổng quát.
- Pilot chưa đánh giá phát hiện trực tuyến khi chưa biết onset (N3).
- Kit Compose chưa được xác minh trong chiến dịch tiếp theo; các sửa đổi từ pilot vẫn được ghi là chưa xác minh trên chiến dịch thực.

## Trích dẫn và ghi nhận

Xem [CITATION.cff](CITATION.cff). Tác giả: Trương Anh Kỳ, FPT University. Giảng viên hướng dẫn: TS. Trần Thanh Trúc và TS. Nguyễn Sĩ Thìn, FPT University.

## Giấy phép

MIT. Xem [LICENSE](LICENSE) và [thông báo bên thứ ba](THIRD_PARTY_NOTICES.md).
