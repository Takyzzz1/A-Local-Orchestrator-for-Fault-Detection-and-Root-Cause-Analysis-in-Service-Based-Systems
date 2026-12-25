[English](README.md) | Tiếng Việt

# LogRCA

**Workbench cục bộ, chỉ đọc, hỗ trợ phát hiện lỗi và phân tích nguyên nhân gốc trong hệ thống microservice.** Công cụ phân tích snapshot sự cố, telemetry và topology dịch vụ, xếp hạng các ứng viên kèm bằng chứng, và có thể từ chối kết luận khi đầu vào chưa đầy đủ.

![Kiến trúc LogRCA](docs/images/architecture.png)

## Điểm chính

- Đánh giá trên các tập phát triển giữ lại theo hệ thống và loại lỗi, với cách chia fold phù hợp.
- Kết hợp tín hiệu đồ thị và phi đồ thị trong phương pháp xếp hạng P1.
- Hỗ trợ từ chối kết luận khi thiếu telemetry hoặc bằng chứng cần thiết.
- Chạy cục bộ; suy luận Qwen tùy chọn tách biệt với luồng xếp hạng đã đóng băng.
- Có bộ công cụ thu thập dựa trên Compose và báo cáo pilot mô tả gồm 12 slot.

## Kết quả đã báo cáo

| Đánh giá | P1 | max_z | Phạm vi |
|---|---:|---:|---|
| RCAEval phát triển, giữ lại loại lỗi | Hit@1 0.8607 | không báo cáo | 11 fold |
| RCAEval phát triển, giữ lại hệ thống | Hit@1 0.8814 | không báo cáo | 3 fold |
| GAIA MicroSS, holdout bên ngoài | Hit@1 19,63%; Hit@3 48,81% | không báo cáo | 963 ca |
| Hotel v4.1 | Hit@1 3/7; Hit@3 6/7; MRR 0,671 | Hit@1 2/7; Hit@3 6/7; MRR 0,556 | mô tả, n = 7 |
| Pilot thu thập N1-N6 | Hit@1 5/6; Hit@3 6/6 | 4/6; 6/6 (hậu nghiệm) | mô tả, 6 ca lỗi hợp lệ không phải sham |

Kết quả trên hệ thống bên ngoài thấp hơn đáng kể so với kết quả phát triển. Xem [kết quả và nguồn](docs/results.md) để biết khoảng tin cậy và giới hạn diễn giải.

## Bắt đầu nhanh

Khuyến nghị Python 3.11. Cài phụ thuộc và khởi động Workbench cục bộ:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[app]"
$env:PYTHONPATH = 'src;scripts'
python -m uvicorn logrca.api:app --host 127.0.0.1 --port 8816
```

Mở <http://127.0.0.1:8816/v3/>. Snapshot ví dụ nằm trong `demo/`.

Kiểm tra hash các file đóng băng và chạy test sản phẩm:

```powershell
python scripts/verify_freeze.py
python -m pytest src/logrca/tests -q --import-mode=importlib -p no:cacheprovider -m "not requires_sealed_bundle"
```

31 test sản phẩm đã pass; 4 test xác minh cần bundle đánh giá niêm phong chưa được công bố. CI loại các test có marker sealed-bundle khỏi lượt chạy sản phẩm. Model Qwen2.5-3B-Instruct Q4_K_M tùy chọn có tại [Hugging Face](https://huggingface.co/bartowski/Qwen2.5-3B-Instruct-GGUF/blob/main/Qwen2.5-3B-Instruct-Q4_K_M.gguf); SHA-256 cần kiểm tra là `9c9f56a391a3abbd5b89d0245bf6106081bcc3173119d4229235dd9d23253f94`. Repo không chứa trọng số model.

## Quy trình thu thập dữ liệu (N1-N6)

Bộ công cụ Compose đã chạy pilot một lần với 12 slot. Trạng thái và bằng chứng được báo cáo theo hướng mô tả, không khẳng định độ chính xác tổng quát:

| Kiểm tra | Trạng thái | Tóm tắt |
|---|---|---|
| N1: nhãn niêm phong | FAIL | 11 nhãn được niêm phong; một slot dừng trước khi tạo nhãn |
| N2: cổng hiệu lực đo được | PARTIAL | 8 slot đạt cổng, 3 slot không đạt, 1 slot fail-stop |
| N3: phát hiện khi chưa biết onset | PARTIAL | Chưa đánh giá replay trực tuyến, độ trễ phát hiện và báo động nhầm trước onset |
| N4: đối chứng sham | PASS | Hai slot sham không có cảnh báo P1 và tập dịch vụ bị ảnh hưởng từ trace rỗng |
| N5: ảnh hưởng theo trace | PARTIAL | Kiểm tra trace ở mức tổng hợp chỉ mang tính mô tả; xem báo cáo pilot |
| N6: toàn vẹn archive | PASS | Đã xác minh đủ 12 archive và chuỗi manifest |

Trong sáu ca lỗi hợp lệ không phải sham, P1 đạt Hit@1 5/6 và Hit@3 6/6. Giá trị `max_z` trong snapshot có sẵn đạt 4/6 và 6/6 sau khi trích hạng hậu nghiệm. Xem [báo cáo pilot](collection/pilot-n1n6/PILOT_REPORT_N1_N6.md), [phương pháp](collection/protocol/METHOD.md) và [danh sách hash](collection/pilot-n1n6/ARCHIVE_SHA256.txt).

## Pipeline và khả năng tái lập

| Giai đoạn | Vai trò |
|---|---|
| T0 | Kiểm tra và chuẩn hóa đầu vào sự cố |
| T1 | Phát hiện tín hiệu lỗi |
| T2 | Xếp hạng ứng viên nguyên nhân gốc |
| TP | Ước lượng dịch vụ bị ảnh hưởng |
| T4 | Giải thích bằng chứng và đề xuất kiểm tra |
| T3 | Trình bày kết quả và độ bất định |

Cấu hình đóng băng là [FREEZE v1](experiments/logrca-product-freeze-20261209/FREEZE.json). Chạy `python scripts/verify_freeze.py` trước khi đánh giá. Xem [protocol đánh giá](docs/evaluation-protocol.md), [kết quả](docs/results.md) và [ghi chú tái lập](docs/reproducibility.md). Repo không phân phối dữ liệu RCAEval thô, nhãn holdout bên ngoài, telemetry pilot hay trọng số model.

## Giới hạn

- Kết quả trên hệ thống bên ngoài thấp hơn kết quả đánh giá phát triển.
- Đồ thị dịch vụ có thể thưa hoặc thiếu cạnh.
- Hotel v4.1 là mẫu mô tả gồm bảy ca hợp lệ.
- Pilot N1-N6 chỉ mang tính mô tả; sáu ca lỗi hợp lệ không chứng minh khả năng tổng quát.
- Chưa đánh giá phát hiện trực tuyến N3 khi chưa biết onset.
- Bộ Compose chưa được xác minh trên chiến dịch sau này. Các sửa đổi từ phát hiện trong pilot được ghi rõ là chưa xác minh trên chiến dịch thật.

## Trích dẫn và ghi nhận

Xem [CITATION.cff](CITATION.cff). Tác giả: Trương Anh Kỳ, FPT University. Ghi nhận: TS. Trần Thanh Trúc và TS. Nguyễn Sĩ Thìn.

## Giấy phép

MIT. Xem [LICENSE](LICENSE) và [thông báo bên thứ ba](THIRD_PARTY_NOTICES.md).
