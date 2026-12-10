# Prompt D3 – Nối pipeline đã đóng băng vào giao diện Workbench /v3/ cũ (thay thế D2 và bản D3 trước)

## Nguyên tắc chính
**GIỮ NGUYÊN giao diện Workbench /v3/ hiện có**: bố cục, 14 mục điều hướng, style, ngôn ngữ VI/EN, kéo thả file, DKG 2D/3D, chat, phát lại và báo cáo.
- KHÔNG tạo trang mới.
- KHÔNG thay bằng giao diện đơn giản hơn.
- Chỉ thay phần lõi suy luận và sửa các nhãn sai.
- Mọi chức năng đang chạy được phải tiếp tục chạy được.

## Bối cảnh
- Repo: `C:\Users\12050\OneDrive\Desktop\LogRCA`.
- Pipeline đã đóng băng nằm ở `experiments/logrca-product-freeze-20261209/`, gồm FREEZE.json, FINAL_RESULTS.md và SELECTION.md. Kết quả gated fusion nằm ở `experiments/logrca-gated-20261209/STEP_GATED_SUMMARY.md`. Endpoint `/api/v3/frozen-analysis` đã có sẵn.
- Hiện trạng:
  - Workbench (`web/logrca-v3/index.html`, `app.js`) vẫn gọi `/api/analyze` với sandbox A4 cũ.
  - Trang `/v3/frozen.html` chạy pipeline mới, nhưng giao diện quá sơ sài.
- RCAEval KHÔNG có tập kiểm tra độc lập: "holdout" trùng 735/735 ca. Mọi số liệu phải ghi là "development – kiểm định chéo".

## Ràng buộc
- Không sửa checkpoint A4, FREEZE.json, splits, labels hay dữ liệu gốc. Không commit `.secrets/`.
- Không hiển thị con số nào không truy được về FINAL_RESULTS.md, SELECTION.md hoặc STEP_GATED_SUMMARY.md.
- Mọi suy luận phải chạy được trên CPU.

## Bước 0 – Kiểm tra rò rỉ trong demo (báo lại trước khi sửa giao diện)
- Mô hình mà `/api/v3/frozen-analysis` đang dùng được huấn luyện trên những ca nào?
- Các ca development dùng để demo có nằm trong tập huấn luyện của mô hình đó không?
- Nếu có, mỗi ca development phải được suy luận bằng **mô hình của fold mà ca đó bị giữ ngoài**.
  - Nếu chưa lưu checkpoint theo fold, huấn luyện lại đúng cấu hình đã đóng băng cho từng fold. Ghi SHA-256 vào `FREEZE_FOLDS.json`.
  - Kiểm tra: dự đoán phải khớp file OOF dùng cho FINAL_RESULTS.md. Báo số ca khớp trên tổng số ca.
- Mô hình fit trên toàn bộ dữ liệu chỉ dùng cho dữ liệu mới do người dùng tải lên.

## Bước 1 – Thay lõi suy luận trong Workbench
- Sau khi parse input (A · INGEST), luồng phải là: dựng DKG với cutoff → tính feature (RW, RWPE, PPR, z-score) → chạy pipeline đóng băng → áp ngưỡng hiệu chỉnh → trả kết quả. Tất cả qua một endpoint, có thể mở rộng `/api/analyze` hoặc gọi `/api/v3/frozen-analysis`.
- Áp dụng cho cả 2 nguồn dữ liệu:
  - "Dùng mẫu": ca development, dùng mô hình fold theo Bước 0.
  - Kéo thả hoặc dán log/trace/metric mới: dùng mô hình fit trên toàn bộ dữ liệu.
- Giữ nguyên định dạng dữ liệu mà các panel B, C và D đang đọc. Nếu phải đổi, viết adapter để các panel cũ vẫn hiển thị đúng.

## Bước 2 – Sửa các control và nhãn trong giao diện cũ
1. **Ô chọn "Model"** (trong B · DKG VIEW):
   - P1 · Weighted logit fusion (chính, mặc định).
   - P3 · Late Fusion Dense (so sánh).
   - P0 · Independent GATv2 (so sánh).
   - G2 · Per-node gate (so sánh, nếu có checkpoint).
   - P2 · Joint: để disabled, tooltip "Bị chặn: ca, nhóm và thời gian không khớp giữa các tác vụ".
   - Bỏ hoặc gắn nhãn "lịch sử" cho "own control · Cascade/Weighted" nếu chúng không thuộc pipeline đóng băng.
2. **Ô "Prediction scope"**:
   - Đổi "Development · in-sample" và "T3-evaluated · out-of-sample" thành "Ca development (mô hình fold, kiểm định chéo)" và "Dữ liệu mới (mô hình đầy đủ)".
3. **Giữ ô Normal / Remove edges / Shuffle edges** và cho nó chạy với P1. Đây là phần demo ablation rất tốt, cho thấy bỏ cạnh làm kết quả thay đổi.
4. **DKG 2D/3D**:
   - Tô nút gốc dự đoán theo độ tin cậy đã hiệu chỉnh.
   - Tô các dịch vụ bị ảnh hưởng.
   - Vẽ nổi bật đường gọi từ gốc.
   - Tooltip của nút hiện điểm từng nguồn (GATv2, MLP, RF, max_z) và trọng số P1.
5. **Panel "Scope and confidence"** hiện thẻ độ tin cậy cho mỗi tác vụ (GNN0, GNN1, GNN2, GNN-P): accuracy trên ca được trả lời, coverage và ngưỡng, ghi nhãn "development – kiểm định chéo". Khi từ chối, ghi lý do bằng lời, ví dụ "xác suất đã hiệu chỉnh 0,41 < ngưỡng 0,55".
6. **Ca development:** sau khi suy luận, hiện nhãn đúng để so sánh, kèm tên mô hình fold đã dùng.
7. **Mục 12 "Mô hình & đánh giá":**
   - Thay panel "Registered model modes" bằng bảng đọc từ FREEZE.json.
   - Thêm bảng kết quả sản phẩm từ FINAL_RESULTS.md.
   - Thêm nút "Tự kiểm định": chạy lại các ca development bằng mô hình fold tương ứng. Kết quả phải khớp FINAL_RESULTS.md. Có nút tải CSV.
8. **Runtime và health:**
   - Báo pipeline đóng băng là verified theo SHA-256.
   - A4 chỉ hiện là "sandbox lịch sử".
   - Xóa "26R holdout AUC 0.564" và mọi chữ "holdout" hay "out-of-sample" trong luồng RCAEval.
9. **Banner "Pipeline RCAEval mới":** xóa banner và link tới frozen.html, vì Workbench giờ đã là pipeline mới. Giữ frozen.html làm trang kiểm thử nội bộ, không đưa lên menu.
10. **Mục 11 "Pipeline":** sơ đồ các bước khớp kiến trúc trong luận văn: MLP baseline + GATv2 FULL → P1 (chính) / Dense (so sánh) → hiệu chỉnh nhiệt độ → ngưỡng abstain.
11. **Tên nhiệm vụ trên giao diện:** đặt theo chức năng, không theo phương pháp, giống đề án. Áp dụng cho mọi nhãn, thẻ, bảng và cả bản EN.

    | Tên hiển thị | Mã cũ | Ghi chú phương pháp |
    |---|---|---|
    | T0 · Vai trò dịch vụ | GNN0 | Luật; học máy chỉ gợi ý |
    | T1 · Phát hiện lỗi | GNN1 | P1 |
    | T2 · Nguyên nhân gốc | GNN2 | P1 |
    | TP · Lan truyền ảnh hưởng | GNN-P | max_z sớm; GATv2 so sánh |

    - **Chỉ đổi nhãn hiển thị.** KHÔNG đổi tên biến, key JSON, tên file, checkpoint hay FREEZE.json, để giữ nguyên hash và test. Thêm một bảng ánh xạ tên hiển thị ↔ mã cũ trong mã giao diện.
    - Với TP, hiện thêm cột "GATv2 (so sánh)" bên cạnh kết quả max_z khi chọn chế độ so sánh, lấy số theo E_SUMMARY.md (E1-GATv2/system).
    - Thêm test: không còn chuỗi "GNN0", "GNN1", "GNN2", "GNN-P" trong phần chữ hiển thị.

## Bước 3 – Kiểm thử
- Toàn bộ chức năng cũ vẫn chạy: parse file, DKG 2D/3D, chat, phát lại, báo cáo, đổi VI/EN.
- Test rò rỉ: mỗi ca development được suy luận bằng mô hình fold không chứa ca đó.
- Test tự kiểm định: kết quả khớp FINAL_RESULTS.md.
- Test nhập liệu mới: một ca hợp lệ, một ca thiếu dữ liệu và một ca có đồ thị không cạnh.
- Test chuỗi cấm: không còn "out-of-sample", "26R holdout", "N/A · not in mentor" hay "checkpoint unavailable".
- Chạy toàn bộ test (trước đó 81 test pass) và báo số lượng.

## Bước 4 – Báo cáo
- Kết quả Bước 0.
- Danh sách file đã sửa.
- Thời gian CPU của từng bước.
- Ảnh chụp lưu trong `docs/screenshots/`:
  - `wb_ingest.png`
  - `wb_dkg_p1.png`
  - `wb_dkg_dense.png`
  - `wb_edges_removed.png`
  - `wb_abstain.png`
  - `wb_models.png`
  - `wb_selfcheck.png`
