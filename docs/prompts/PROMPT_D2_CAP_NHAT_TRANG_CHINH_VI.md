# Prompt D2 – Đồng bộ trang chính /v3/ với pipeline đã đóng băng

## Bối cảnh
- Repo: `C:\Users\12050\OneDrive\Desktop\LogRCA`.
- Pipeline sản phẩm đã đóng băng nằm trong `experiments/logrca-product-freeze-20261209/FREEZE.json`, với `FINAL_RESULTS.md` và `SELECTION.md`. Trang `/v3/frozen.html` đã dùng pipeline này.
- Trang chính `/v3/` (`web/logrca-v3/index.html`, `app.js`) vẫn chạy mô hình sandbox A4 cũ qua `/api/analyze`, và còn các nhãn lỗi thời mâu thuẫn với luận văn:
  - Panel "Registered model modes" ghi "P1 N/A · not in mentor method diagram", "P3 Late Fusion · checkpoint unavailable" và "P2 checkpoint unavailable".
  - Bộ lọc mẫu có tùy chọn "T3-evaluated · out-of-sample".
  - Chuỗi độ tin cậy nhắc tới "26R holdout AUC 0.564" và "development/holdout scope".
  - Runtime hiển thị "A4 hash verified" như mô hình chính.
- RCAEval KHÔNG có tập kiểm tra độc lập: "holdout" trùng 735/735 ca với tập huấn luyện. Mọi số liệu phải ghi là "development – kiểm định chéo".

## Ràng buộc
- Không sửa checkpoint A4, splits, labels hay dữ liệu gốc.
- Không sửa FREEZE.json hay các checkpoint đã đóng băng; chỉ đọc chúng.
- Không commit `.secrets/`.
- Không đưa ra con số nào không có trong FINAL_RESULTS.md, SELECTION.md hoặc STEP_GATED_SUMMARY.md.

## Việc cần làm
1. **Mặc định là pipeline mới.**
   - Khi mở `/v3/`, phần đầu trang phải là pipeline RCAEval đã đóng băng: nhúng giao diện của frozen.html hoặc chuyển hướng tới đó.
   - Workbench A4 cũ chuyển sang mục riêng, đặt tên "Sandbox lịch sử (A4 – không phải mô hình sản phẩm)".
2. **Thay panel "Registered model modes"** bằng bảng đọc từ FREEZE.json/SELECTION.md:
   - P1 (weighted logit fusion): CHÍNH.
   - P3-Dense late fusion: so sánh.
   - P0 và P3-GATv2: so sánh.
   - G1, G2, G3 (gated fusion): so sánh, không vượt P1.
   - P2 joint training: BỊ CHẶN, kèm lý do (ca, nhóm và thời gian không khớp giữa các tác vụ).
   - GNN3-LLM: hướng phát triển, chưa triển khai.
3. **Thêm thẻ "Độ tin cậy sản phẩm"** cho mỗi tác vụ GNN0, GNN1, GNN2 và GNN-P, ghi accuracy trên ca được trả lời, coverage và ngưỡng abstain, lấy từ FINAL_RESULTS.md. Ghi rõ "development – kiểm định chéo; ca dưới ngưỡng sẽ từ chối trả lời".
4. **Xóa hoặc đổi chữ lỗi thời:**
   - "T3-evaluated · out-of-sample" → "Ca development (kiểm định chéo)".
   - Bỏ mọi chữ "holdout" và "26R holdout AUC 0.564" khỏi luồng RCAEval. Nếu vẫn giữ cho A4 sandbox thì gắn nhãn "lịch sử".
   - `/api/health` báo checksum SHA-256 của FREEZE (trạng thái verified) làm runtime chính; A4 chỉ hiển thị là sandbox.
5. **Kiểm thử:**
   - Thêm test để không còn chuỗi "out-of-sample", "26R holdout", "N/A · not in mentor" hay "checkpoint unavailable" trong HTML/JS của luồng chính.
   - Thêm test để panel phương pháp khớp FREEZE.json.
   - Chạy toàn bộ test (trước đó 81 test pass) và báo số lượng.
6. **Báo cáo:**
   - Danh sách file đã sửa.
   - Ảnh chụp màn hình `/v3/` sau khi sửa: lưu `docs/screenshots/v3_main_after.png` và `docs/screenshots/v3_frozen_p1.png`, `v3_frozen_dense.png`.
   - Xác nhận các con số hiển thị khớp FINAL_RESULTS.md.
