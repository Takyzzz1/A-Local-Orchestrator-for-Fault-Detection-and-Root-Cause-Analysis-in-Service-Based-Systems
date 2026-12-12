# RCAEval v1: metadata chia development

Thư mục này chứa metadata chia tập cho **735 ca RCAEval** dùng trong development. Không chứa metric, log, trace hay dữ liệu telemetry. Danh mục holdout cũ đã bị hủy vì trùng **735/735 ID** với development; không có tập kiểm tra độc lập RCAEval.

## Các tệp

- `train.parquet`: bảng membership theo outer fold và trục. Mỗi dòng là một cặp `(case_id, axis, fold_id)` thuộc train ngoài. `inner_split` lấy nguyên từ split lồng đã lưu (`fit` hoặc `val`). Với dòng `fit`, `crossfit_fold` là 0 hoặc 1 theo GroupKFold cross-fit đã dùng trong FREEZE v1; với dòng `val`, trường này là NULL.
- `validate.parquet`: mỗi dòng là một ca thuộc val ngoài của một fold, có `axis` (`fault` hoặc `system`) và `fold_id`.
- `cases_index.parquet`: một dòng trên mỗi ca, gồm ID, hệ thống, họ lỗi, dịch vụ gốc và fold val ngoài trên mỗi trục.

Đây là biểu diễn long: một ca có nhiều dòng membership vì được dùng trong các lượt train của nhiều fold, nhưng mỗi ca xuất hiện đúng một lần ở val ngoài trên mỗi trục.

## Ví dụ ba tầng: fold giữ riêng Online Boutique

1. **Outer split:** 735 ca được chia thành 245 ca Online Boutique trong val ngoài và 490 ca Sock Shop + Train Ticket trong train ngoài.
2. **Nested split đã lưu:** 490 ca train ngoài được chia thành 396 ca `fit` và 94 ca `val`. Các nhóm này được đọc từ provenance đã lưu; không tính lại hay tự gán.
3. **Cross-fit P1:** hai lượt GroupKFold chỉ áp dụng trên 396 ca `fit`. Mỗi ca `fit` có đúng một `crossfit_fold`; tại lượt đó ca là val OOF, lượt còn lại dùng ca làm fit. 94 ca inner-val có `crossfit_fold = NULL`.

Trong ví dụ, P1 dùng các logit OOF của phần fit để học trọng số. Temperature `T` và ngưỡng `γ*` được fit trên phần fit theo quy trình lưu trong FREEZE v1; mô hình nền được fit theo các phân nhóm inner đã đăng ký. Val ngoài chỉ dùng để chấm. Không dùng val ngoài để chọn mô hình hay hiệu chỉnh.

Kiểm tra cấu trúc đã xác nhận: mỗi ca xuất hiện đúng một lần trong `validate.parquet` trên mỗi trục; train và val ngoài không giao nhau trong từng `(axis, fold_id)`; hai lượt cross-fit không giao nhau và hợp lại bằng toàn bộ phần fit; các dòng inner-val đều có `crossfit_fold` rỗng.

## Số dòng và SHA-256

| Tệp | Số dòng | SHA-256 |
|---|---:|---|
| `train.parquet` | 8.820 | `211fb501b6381135e981890e00c2b82ed6bdcf6e99e8c53123eb0a1e70bfc591` |
| `validate.parquet` | 1.470 | `7f80e03c3575d202af986ec4ecc2d181c019b30e4f8bea616df4e3bdad5c4bb4` |
| `cases_index.parquet` | 735 | `8680bf6c7ee60fbd0647979c8f1a78fa25fe9d72b512f42347f7e5c3344a61ef` |

`FREEZE.json` của sản phẩm v1 có SHA-256 `83105469ace4b8325c0bab8afb8393abc4b985440e68d042207c47a94529c2f5`. Các hash này nhận diện phiên bản đã lưu; khi tái xuất tệp cần chạy lại phép kiểm hash thay vì dựa vào văn bản này.
