# BỘ PROMPT CUỐI CÙNG — LogRCA (MLP baseline + GATv2 + Late Fusion Dense)

> Tệp này **thay thế** `PROMPT_GATV2_IMPROVEMENT_VI.md`. Dùng lần lượt Prompt A → E. Mỗi prompt bắt đầu bằng khối **BỐI CẢNH CHUNG** bên dưới (dán kèm), sau đó là phần riêng của prompt. Mỗi prompt kết thúc ở mốc báo cáo; chỉ chuyển sang prompt sau khi người dùng xác nhận.

---

## BỐI CẢNH CHUNG (dán vào đầu mỗi prompt)

Bạn là kỹ sư nghiên cứu ML làm việc trong repo `LogRCA` (đề án thạc sĩ ứng dụng: *A Local Orchestrator for Fault Detection and Root Cause Analysis in Service-Based Systems*). Hệ thống xử lý **đồ thị phụ thuộc của hệ thống microservice**. Kubernetes chỉ là môi trường của corpus sandbox (Corpus A/B), không phải trọng tâm.

**Dữ liệu**
- RCAEval v2: 735 ca (RE1 375, RE2 270, RE3 90), 3 hệ thống OB/SS/TT, cả 9 tập đã nạp và kiểm chứng sang Parquet. Đánh giá dev bằng 14 fold đã khóa trong `SPLITS.json` (3 theo hệ thống, 11 theo loại lỗi). Holdout RCAEval vẫn **niêm phong**.
- Corpus B (sandbox tự tiêm lỗi): 168 sự cố dev, 5 họ (LOFO). Holdout đã mở một lần trước đây, **không dùng lại** để chọn mô hình.

**Kết quả đã có (không chạy lại)**
- Bước 0: p90 khoảng cách gốc–nạn nhân = 2 hop; 16/229 ca cần 3 hop; walk GNN0 cũ dài trung bình < 0,60 bước.
- Bước 1 (`experiments/gatv2-rw-fusion-20261208/`, commit `c6f77e1`): không biến thể GATv2 nào qua cổng. GNN0 tốt nhất 0,2417 < RF_STRICT 0,3462. GNN2 GATv2+PPR 0,7811 / 0,7612 < RF_full 0,8322 / 0,8647. RF+PPR bỏ cạnh ≥ RF+PPR cạnh thật. PPR chọn α = 0,15 ở 14/14 fold. GNN1 Corpus B GATv2+PPR 0,9612 vs luật probe 0,9467, không qua cổng. GNN-P GATv2+PPR < max_z.

**Kiến trúc cuối cùng (theo định hướng người hướng dẫn)**
- *Tầng 1 – mô hình gốc, huấn luyện độc lập (P0)* cho mỗi nhiệm vụ GNN0, GNN1, GNN2, GNN-P:
  - **MLP baseline**: cùng đặc trưng nút (telemetry + bit quan sát + đặc trưng random walk), **không truyền tin qua cạnh**.
  - **GATv2 FULL**: GATv2 có hướng, nhiều loại cạnh, residual + LayerNorm, Jumping Knowledge, virtual node; đầu vào gồm đặc trưng random walk tốt nhất của Bước 1 (PPR hai chiều, RWPE k=1..16, embedding walk hai chiều + restart với token có z-score).
  - Mốc tham chiếu không dùng đồ thị: RF_full (GNN2), RF_STRICT (GNN0), max_z (GNN-P, GNN2), luật probe (GNN1), prior.
- *Tầng 2 – Late Fusion mạng Dense (P3, ứng viên phương pháp chính)*: với mỗi nút/ứng viên, ghép **logit out-of-fold** của MLP + GATv2 (+ RF + logit các head khác) → Dense (MLP 1 lớp ẩn) → head riêng mỗi nhiệm vụ (softmax/sigmoid) = **kết quả cuối**.
- *Phương pháp so sánh*: P0 (từng mô hình riêng), P1 (cộng logit chuẩn hóa có trọng số trong cùng nhiệm vụ), P2 (huấn luyện chung L = Σ λᵢLᵢ), P3-Dense, P3-GATv2 (đầu kết hợp là 1 lớp GATv2).
- *Ngoài phạm vi*: GNN3 (đề xuất hành động) và LLM planner — **không chạy**, ghi là hướng phát triển.

**Ràng buộc bắt buộc**
- Chỉ dùng development; không mở, đọc hay chấm holdout trừ khi người dùng xác nhận bằng văn bản trong Prompt C.
- Mỗi thí nghiệm có `PREREG_*.md` kèm SHA-256 input, commit trước khi chạy. Seed 1305, 1306, 1307; cùng ngân sách epoch giữa các biến thể; mỗi lần đổi một yếu tố.
- Logit đưa vào fusion phải là **pre-softmax và out-of-fold**: với mỗi fold ngoài, cross-fit bên trong phần fit để có logit OOF cho fit; logit trên val chỉ dùng để chấm. Logit không OOF → dừng, báo lỗi.
- Không sửa split, nhãn, dữ liệu thô, checkpoint A4 hay artifact cũ. Output ghi thư mục mới, mở file mode `"x"`. Không commit `.secrets/`.
- Báo **số ca duy nhất (n)** bên cạnh số lượt (fold chồng lặp: trục loại lỗi 466 ca duy nhất / 1.575 lượt; trục hệ thống 221 / 295).
- Kiểm tra RAM ≥ 3 GiB và ổ đĩa ≥ 3 GiB trước mỗi fold; thiếu thì ghi BLOCKED, không bịa kết quả.

**Cổng chấp nhận**
1. Hơn **mốc mạnh nhất** của nhiệm vụ (lấy max của MLP, RF, max_z, luật probe, prior) với cận dưới CI bootstrap ghép cặp theo fold/họ > 0.
2. Bản dùng logit GATv2 từ đồ thị **bỏ cạnh** và **xáo cạnh** làm mất ≥ 1/2 mức tăng (chứng minh đóng góp của đồ thị).
3. Họ/hệ thống yếu nhất không giảm.
4. Báo SD giữa seed.
Không đạt → ghi "không đạt", không tinh chỉnh lại trên cùng dữ liệu.

---

## PROMPT A — Mô hình gốc: MLP baseline + GATv2 FULL (Bước 2)

```
[Dán BỐI CẢNH CHUNG]

Nhiệm vụ: huấn luyện mô hình gốc tầng 1 và lưu logit OOF cho fusion.

1. Viết scripts/train_base_models.py và tests (kích thước tensor, OOF không rò rỉ, mask cạnh).
2. MLP baseline: 2 lớp ẩn, cùng đặc trưng nút với GATv2, không dùng cạnh. Một mô hình mỗi nhiệm vụ.
3. GATv2 FULL: như mô tả trong BỐI CẢNH CHUNG. Độ sâu L ∈ {2, 3, 4, 6}, chọn L trên fit. Một encoder mỗi nhiệm vụ (P0).
4. Ablation GATv2 tại L đã chọn (mỗi lần bỏ một thứ): −JK, −virtual node, −RWPE, −PPR, −embedding walk, −toàn bộ đặc trưng random walk, cạnh vô hướng, bỏ cạnh, xáo cạnh.
5. Thứ tự chạy: GNN2 → GNN-P → GNN1 → GNN0; RCAEval 14 fold và Corpus B 5 họ.
6. Lưu logit OOF (cross-fit trong phần fit) + logit val cho: MLP, GATv2 FULL, GATv2 bỏ cạnh, GATv2 xáo cạnh, RF tham chiếu. Ghi manifest SHA-256.
7. Báo cáo STEP2_SUMMARY.md: bảng mỗi nhiệm vụ gồm mốc mạnh nhất | MLP | GATv2 P0 cũ | GATv2 FULL | các ablation | bỏ cạnh | xáo cạnh; CI, SD seed, n duy nhất; đường cong điểm theo L.
8. Cập nhật PROJECT_STATE.md. Dừng và báo cáo.
```

## PROMPT B — Late Fusion mạng Dense và các phương pháp so sánh (Bước 3)

```
[Dán BỐI CẢNH CHUNG]

Nhiệm vụ: tạo kết quả cuối bằng Late Fusion Dense và so sánh với P0, P1, P2. Chỉ dùng logit OOF đã lưu ở Prompt A (kiểm tra SHA-256 trước).

1. P3-Dense (phương pháp chính ứng viên):
   - Input mỗi nút/ứng viên: [logit MLP ‖ logit GATv2 FULL ‖ logit RF ‖ logit các head khác], chuẩn hóa fit-only.
   - Dense: 1 lớp ẩn (32–64), dropout; head riêng mỗi nhiệm vụ. GNN2 dùng loss listwise theo sự cố.
   - Huấn luyện chỉ trên logit OOF của fit; chấm trên val.
   - Biến thể đối chứng: thay logit GATv2 bằng logit GATv2 bỏ cạnh / xáo cạnh; bỏ hẳn logit GATv2 (chỉ MLP + RF).
2. P3-GATv2: thay Dense bằng 1 lớp GATv2 trên logit; cùng các đối chứng.
3. P1: cộng logit chuẩn hóa z theo ca, w ≥ 0 học trên fit. Báo w của từng nguồn và CI 95% của w_GATv2.
4. P2: một encoder chung 4 head, L = Σ λᵢLᵢ; so sánh λ cố định, Kendall (uncertainty), GradNorm. Chỉ gộp loss khi hàng/nhóm/thời gian khớp.
5. Báo cáo STEP3_SUMMARY.md: mỗi nhiệm vụ một bảng gồm
   mốc mạnh nhất | MLP (P0) | GATv2 FULL (P0) | P1 | P2 | P3-Dense | P3-GATv2 | P3-Dense không GATv2 | P3-Dense GATv2 bỏ cạnh | P3-Dense GATv2 xáo cạnh;
   kèm CI, SD seed, n duy nhất, kết luận đạt/không đạt cổng.
6. Cập nhật PROJECT_STATE.md. Dừng và báo cáo.
```

## PROMPT C — Chọn phương pháp chính, ngưỡng sản phẩm và đóng băng (Bước 4)

```
[Dán BỐI CẢNH CHUNG]

Nhiệm vụ: chọn pipeline cuối cho ứng dụng và chứng minh mức tin cậy ≥ 70%.

1. Với mỗi nhiệm vụ, chọn phương pháp chính theo quy tắc đã đăng ký: P3-Dense nếu đạt cổng; nếu không, phương pháp đơn có điểm dev cao nhất (ghi rõ là MLP, GATv2 hay RF). Ghi lý do vào SELECTION.md.
2. Risk–coverage cho phương pháp đã chọn: chọn ngưỡng tin cậy trên fit để độ chính xác trên các ca được trả lời ≥ 0,70; báo độ chính xác và coverage trên val; ca dưới ngưỡng → abstain.
3. Hiệu chỉnh nhiệt độ (temperature scaling) trên OOF fit; báo ECE trước/sau.
4. Huấn luyện lại phương pháp đã chọn trên toàn bộ dev với cấu hình đã khóa; lưu checkpoint + CHECKPOINTS.sha256 + FREEZE.json (cấu hình, ngưỡng, nhiệt độ, SHA input).
5. Xác nhận một lần (CHỈ khi người dùng trả lời "đồng ý mở holdout" trong chat): chạy pipeline đã đóng băng đúng một lần trên holdout RCAEval niêm phong; không chỉnh gì sau đó. Nếu chưa có xác nhận, dừng ở bước 4 và hỏi.
6. Báo cáo FINAL_RESULTS.md: bảng cuối mỗi nhiệm vụ (dev và holdout nếu có), mức tin cậy tại ngưỡng, coverage, so với mốc 70%. Cập nhật PROJECT_STATE.md.
```

## PROMPT D — Tích hợp ứng dụng (Bước 5)

```
[Dán BỐI CẢNH CHUNG]

Nhiệm vụ: đưa pipeline đã đóng băng ở Prompt C vào ứng dụng.

1. Orchestrator (src/logrca/): mỗi nhiệm vụ chạy MLP + GATv2 → Late Fusion Dense theo FREEZE.json; kiểm tra SHA-256 checkpoint trước khi nạp; sai hash hoặc thiếu đặc trưng → degraded/abstain có lý do.
2. Áp ngưỡng tin cậy đã chọn: dưới ngưỡng → abstain; hiển thị độ tin cậy đã hiệu chỉnh.
3. Giao diện web/logrca-v3: thêm (a) đóng góp của từng nguồn vào kết quả cuối (MLP / GATv2 / RF, từ Dense hoặc P1), (b) đường lan truyền từ gốc dự đoán (attention/PPR, tối đa 3 đường), (c) nhãn phương pháp đang dùng; phương pháp chưa đạt cổng gắn nhãn "thăm dò".
4. Giữ tách bạch replay và suy luận trực tiếp. GNN3 hiển thị "chưa triển khai – hướng phát triển"; LLM chỉ ở chế độ giải thích thăm dò.
5. Đo thời gian suy luận CPU mỗi snapshot và kích thước đồ thị lớn nhất chạy được; ghi vào PERF.md.
6. Thêm test trong src/logrca/tests/ cho đường suy luận mới; chạy toàn bộ test. Tạo 3–5 fixture demo (dev, đã gắn nhãn split).
7. Cập nhật README (cách chạy) và PROJECT_STATE.md. Dừng và báo cáo.
```

## PROMPT E — Cập nhật tài liệu cho nhất quán (Bước 6)

```
[Dán BỐI CẢNH CHUNG]

Nhiệm vụ: làm cho mọi tài liệu khớp với kết quả cuối.

1. Đề án (Claude outputs/De_an_thac_si_LogRCA_ban_thao.docx là tài liệu chính): xuất danh sách số liệu cần điền cho các bảng "CHỜ KẾT QUẢ" (Bảng 4.5–4.16) từ STEP2/STEP3/FINAL_RESULTS, dạng CSV có cột: bảng, ô, giá trị, tệp nguồn, SHA-256. Không tự sửa file Word.
2. Báo cáo kỹ thuật cũ docs/paper/final-submission/: đánh dấu "LƯU TRỮ – thay bằng đề án" ở đầu file Markdown; không xóa. Liệt kê các điểm lỗi thời/mâu thuẫn đã biết (RCAEval "chưa đánh giá", "P1 không áp dụng", số liệu trước 05/12 trong Kết luận, GNN1 GRU vs GATv2, 5 seed vs 3 seed, đoạn tiếng Anh ở mục 6.1, hai Hình 9) vào ARCHIVE_NOTES.md.
3. Cập nhật NUMBERS_CHECK: mỗi số trong đề án ↔ tệp nguồn ↔ SHA-256.
4. Cập nhật README, CITATION.cff (nếu cần) và PROJECT_STATE.md với trạng thái cuối: phương pháp chính, mức tin cậy, coverage, những gì chưa làm (GNN3, LLM planner, log thô).
5. Dừng và báo cáo danh sách tệp đã đổi.
```

---

## Ghi chú cho người dùng
- **Thời gian**: Prompt A nặng nhất (nhiều giờ trên CPU). Nếu có GPU qua Colab/Kaggle, chạy Prompt A ở đó; các prompt còn lại chạy được trên máy.
- **Thứ tự bắt buộc**: A → B → C → D → E. Prompt C có bước hỏi xác nhận trước khi mở holdout — chỉ trả lời "đồng ý mở holdout" khi pipeline đã đóng băng xong.
- **Nếu thiếu thời gian**: tối thiểu chạy A (chỉ GNN2 và GNN-P) → B (chỉ P3-Dense và P1) → C (bước 1–4) → D (mục 1–3) → E.
