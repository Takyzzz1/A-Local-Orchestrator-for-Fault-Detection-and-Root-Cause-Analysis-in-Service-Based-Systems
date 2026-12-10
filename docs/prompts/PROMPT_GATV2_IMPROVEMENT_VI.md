# PROMPT — Cải thiện LogRCA theo hướng GNN GATv2 toàn mạng + random walk đủ sâu + fusion logit

## Vai trò
Bạn là kỹ sư nghiên cứu ML làm việc trong repo `LogRCA`. Hãy cải thiện các mô hình GNN0, GNN1, GNN2 và GNN-P theo hướng **GATv2 trên DKG cho toàn mạng**, áp dụng **random walk đủ sâu** và **fusion logit (P1/P2/P3)** theo hướng của thầy hướng dẫn. Mọi kết luận phải có số liệu và đối chứng.

## Bối cảnh đã xác minh (đọc trước khi làm)
- `PROJECT_STATE.md`, `DECISIONS.md`, `Claude outputs/SECTION_MODEL_IMPROVEMENT_PLAN_VI_EN.md` (Bảng 6.6a–c), `Claude outputs/SECTION_6_4_MENTOR_COMPARISON_VI_EN.md`.
- Random walk hiện có: `scripts/run_rcaeval_random_walk.py`, kết quả ở `runs/rcaeval-v2/rw-baselines/` (`SUMMARY.md`, `GATES.json`, `SELECTED.csv`).
- Probe độ sâu: `scripts/explore_gnn2_depth.py`, `experiments/model-improvement-20261205/`.
- Mô hình ứng dụng: `scripts/gnn_app_models.py`, `scripts/logrca_gnn.py`, `scripts/train_a4.py`.
- Fusion cũ: `scripts/train_split_v2_fusion.py`, `scripts/compare_phase4x_joint_fusion.py`, `scripts/compare_gnn2_cnn_late_fusion.py`.

Các sự thật đã biết:
1. Walk GNN0 chỉ đi theo chiều cạnh và `break` ở nút cụt; cửa sổ ngữ cảnh chỉ ±3, nên thực tế walk rất ngắn. Token walk chỉ gồm bin bậc vào/ra (16 token).
2. PPR GNN2 chọn α = 0,55 ở 14/14 fold, tức khoảng 1,2 bước kỳ vọng (α/(1−α)), và đây là biên dưới của lưới.
3. GNN2 Hit@1: RF_full 0,865 > GATv2 0,818 > random walk 0,554. GNN-P: max_z thắng PPR ở cả 14 fold.
4. Tăng độ sâu GATv2: L4 − L2 = +0,020, CI [0; 0,06]; L6 thấp hơn L2 (over-smoothing).
5. P0/P2/P3 trên dev: mọi CI chứa 0. P3 bỏ cạnh trên v5 (0,600) cao hơn P3 có cạnh (0,533).

## Ràng buộc bắt buộc
- Chỉ dùng development: LOFO theo họ (Corpus B) và 14 split fit/val đã khóa (RCAEval). **Không mở, không đọc, không chấm holdout/Test; không giải mã nhãn niêm phong.**
- Mô hình chính vẫn là **GATv2 trên DKG**. Random walk chỉ dùng làm đặc trưng đầu vào hoặc cách lấy mẫu láng giềng, không thay thế GATv2.
- Không sửa checkpoint A4 đã khóa, split, nhãn hay dữ liệu thô. Output ghi vào thư mục mới và mở file bằng mode `"x"`.
- Mỗi thí nghiệm phải có preregistration markdown được commit trước khi chạy, kèm SHA-256 của input, giống `PREREG_RW.md`.
- Dùng seed 1305, 1306, 1307; cùng ngân sách epoch giữa các biến thể; mỗi lần chỉ đổi một yếu tố.
- Logit dùng cho fusion phải là **pre-softmax và out-of-fold**. Softmax chỉ ở head cuối. Không cộng logit khác mapping nhãn.

## Cổng chấp nhận (áp dụng cho mọi bước)
Một thay đổi chỉ được chấp nhận khi đạt đủ:
- (a) Hơn đối chứng mạnh nhất với CI bootstrap cặp theo họ/fold có cận dưới > 0. Đối chứng mạnh nhất là: GNN2 → **RF_full**; GNN-P → **max_z**; GNN0 → **RF_STRICT**; GNN1 → luật probe.
- (b) Bản **xáo cạnh** và bản **bỏ cạnh** làm mất ít nhất một nửa mức tăng.
- (c) Họ/hệ thống yếu nhất không giảm.
- (d) Độ lệch chuẩn giữa seed được báo cáo.

Không đạt cổng thì ghi "không đạt", không tinh chỉnh lại trên cùng dữ liệu để vượt cổng.

## Nhiệm vụ

### Bước 0 — Chẩn đoán độ sâu cần thiết (làm trước)
Script mới `scripts/audit_graph_depth_need.py`, output ở `runs/rcaeval-v2/depth-audit/` và `experiments/depth-audit/`:
- Đường kính đồ thị và phân bố số node, cạnh và nút cụt (out-degree = 0) của từng hệ thống/họ.
- Phân bố khoảng cách hop từ root thật đến các node bị ảnh hưởng (có hướng và vô hướng). Báo % ca ≤ 1, 2, 3 và ≥ 4 hop.
- Độ dài thực tế của walk trong `contexts()` hiện tại: mean, median, p10, p90, và % walk dừng trước 3 bước.
- Kết luận ghi rõ: độ sâu cần thiết K* (ví dụ p90 khoảng cách root–nạn nhân), dùng để đặt tham số ở Bước 1–2.

### Bước 1 — Random walk đủ sâu
Module mới `scripts/rw_features.py`, có unit test với đồ thị tổng hợp:
1. **Walk không bị cắt:** thêm cạnh ngược có nhãn quan hệ (`call`, `called_by`); ở nút cụt thì restart về nút đầu thay vì `break`. Giữ biến thể cũ làm đối chứng.
2. **Cửa sổ theo độ sâu:** ngữ cảnh ±K với K ∈ {3, K*, 2·K*}; độ dài walk ≥ 2·K*.
3. **Token có tín hiệu:** token = (bin bậc vào, bin bậc ra, bin z-score telemetry trước cutoff). Chỉ dùng dữ liệu trước cutoff.
4. **RWPE:** với mỗi node, xác suất quay về sau k bước, k = 1…16 (đường chéo của (D⁻¹A)^k), tính cho cả đồ thị có hướng và vô hướng.
5. **PPR theo ứng viên:** PPR khởi động lại từ từng ứng viên root, đi hai chiều với trọng số riêng cho chiều ngược. Lưới α ∈ {0,15; 0,3; 0,55; 0,75; 0,9; 0,95}. Báo α được chọn ở mỗi fold và số bước kỳ vọng α/(1−α).

Đánh giá từng đặc trưng khi đưa vào RF và GATv2 hiện có (mỗi lần một đặc trưng), so với bản cũ và bản xáo cạnh.

### Bước 2 — Encoder GATv2 chung cho toàn mạng
File mới `scripts/gatv2_shared_encoder.py`, kèm test kích thước tensor:
- GATv2 **có hướng, nhiều loại cạnh** (`call`, `called_by`, `co_host` nếu có): mỗi loại một phép chiếu riêng hoặc edge_attr one-hot.
- Residual + LayerNorm như `gnn_app_models.py`, và thêm **jumping knowledge** (concat hoặc attention trên đầu ra mọi lớp).
- **Virtual node** (hoặc một lớp global attention) để mọi node nhận thông tin toàn đồ thị.
- Đầu vào: đặc trưng hiện có + RWPE + PPR (Bước 1).
- Bốn head: GNN0 (loại thực thể), GNN1 (lỗi), GNN2 (điểm root theo node), GNN-P (ảnh hưởng theo horizon). Mỗi head xuất logit pre-softmax.
- Ablation (mỗi lần bỏ một thứ): độ sâu L ∈ {2, 3, 4, 6}, có/không JK, có/không virtual node, có/không RWPE, có/không PPR, cạnh có hướng hay vô hướng. Báo đường cong Hit@1/AP theo L để kiểm tra over-smoothing.
- Huấn luyện từng head riêng trước (P0) để có baseline và lưu logit OOF.

### Bước 3 — Fusion logit (hướng của thầy)
Script mới `scripts/fusion_logits_v2.py`; mọi đầu vào là logit OOF của Bước 2 và các baseline:
- **P1 – cộng logit có trọng số, trong cùng nhiệm vụ (cùng mapping):**
  - GNN2: `s = w1·GATv2 + w2·RF_full + w3·PPR + w4·max_z`.
  - GNN-P: `s = w1·max_z + w2·PPR_từ_root + w3·GATv2_impact`.
  - Chuẩn hóa từng nguồn theo ca (z-score hoặc temperature fit trên fit split) trước khi cộng. w học trên fit (logistic/ranking loss, w ≥ 0). Báo w và CI của w_GATv2: nếu bằng 0 thì đồ thị không đóng góp.
- **P2 – joint fine-tuning:** encoder chung, L = Σ λᵢ·Lᵢ. So sánh λ cố định, uncertainty weighting (Kendall) và GradNorm. Chỉ gộp loss khi row/group/time khớp.
- **P3 – late fusion:** concat logit OOF của mọi head + RF + RWPE theo node → (a) MLP và (b) 1 lớp GATv2 trên đồ thị → softmax riêng mỗi head. Bắt buộc có bản bỏ cạnh và xáo cạnh cho cả (a) và (b) để tách đóng góp của đồ thị (lần trước P3 bỏ cạnh còn cao hơn).
- **Gated fusion (tùy chọn):** gate theo node quyết định tin GATv2 hay RF.
- Kiểm tra rò rỉ: logit nào không phải OOF thì dừng và báo lỗi.

### Bước 4 — Báo cáo
Ghi vào `experiments/gatv2-rw-fusion-<YYYYMMDD>/`:
- `SUMMARY_VI.md` và `SUMMARY_EN.md`: bảng theo nhiệm vụ gồm cột Baseline mạnh nhất | GATv2 P0 | +RW | Encoder chung | P1 | P2 | P3 | Xáo cạnh | Bỏ cạnh; ghi mẫu số n, CI, SD seed và đạt/không đạt cổng.
- `GATES.json`, CSV theo fold và hệ thống, `SELECTED.csv` (tham số được chọn), và manifest SHA-256 của mọi input/output.
- Mục "Trả lời gợi ý của thầy": walk thực tế dài bao nhiêu trước và sau sửa; dữ liệu có cần độ sâu > 2 không (dựa trên Bước 0); random walk/độ sâu có làm tăng điểm vượt cổng không.
- Ghi rõ mọi kết quả là **thăm dò trên development**, chưa xác nhận; chỉ được xác nhận trên tập v6 chưa mở theo quy tắc chọn đã đăng ký.

## Cách làm việc
- Làm tuần tự Bước 0 → 4. Sau mỗi bước, dừng lại, báo kết quả ngắn gọn và cập nhật `PROJECT_STATE.md` (mục mới có ngày) trước khi sang bước sau.
- Chạy `pytest` cho test mới và test hiện có liên quan trước mỗi lần chạy thí nghiệm.
- Nếu thiếu dữ liệu, file hoặc tài nguyên (RAM, disk, GPU), ghi trạng thái BLOCKED kèm lý do, không bịa kết quả và không thay bằng benchmark khác.
- Không xóa artifact cũ. Không commit `.secrets/`.
