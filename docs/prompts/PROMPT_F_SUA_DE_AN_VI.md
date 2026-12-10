# Prompt F – Hoàn thiện đề án: công thức đúng và đẹp, minh họa mạng nơ-ron, viết có hồn

## 0. Bạn đang làm gì và cho ai
Bạn đang hoàn thiện **đề án thạc sĩ ứng dụng** "LogRCA" của học viên Trương Anh Kỳ (GVHD: TS. Trần Thanh Trúc). Người đọc là **hội đồng chấm**: hiểu học máy, nhưng không theo dõi dự án từ đầu, và mỗi người chỉ có vài phút cho một chương.

Mục tiêu: người đọc gấp đề án lại vẫn trả lời được bốn câu:
1. Bài toán là gì và vì sao khó?
2. Giải pháp hoạt động thế nào? Phải hình dung được, không chỉ đọc thấy công thức.
3. Vì sao giải pháp này tốt hơn cách cũ, và học viên đã làm thế nào để đạt được?
4. Sản phẩm dùng được tới đâu, tin được bao nhiêu, và chỗ nào chưa?

## 1. Nguồn và cách build
- Bản thảo hiện tại: `Claude outputs/De_an_thac_si_LogRCA_ban_thao.docx` (60 trang).
- Mã nguồn bản thảo: `Claude outputs/de_an_src.zip`. Giải nén ra `docs/thesis_src/`.
  - `00_front.txt` … `07_refs.txt`: nội dung, viết bằng markup riêng:
    - `#`, `##`, `###`: đề mục.
    - `- `: gạch đầu dòng. `1) `: danh sách đánh số.
    - `|`: bảng. `@T`: tên bảng.
    - `@IMG file | rộng_cm | chú thích`: hình.
    - `@EQ key`: công thức.
    - `@NOTE`: hộp xanh "Hiểu đơn giản".
    - `@PENDING`: hộp vàng.
    - `@PB`: ngắt trang.
    - Trong dòng: `**đậm**`, `*nghiêng*`, `[[tô sáng]]`.
  - `eqs.py`: toàn bộ công thức viết bằng LaTeX. Chạy pandoc để ra OMML (`eqs.json`).
  - `figs.py`: vẽ hình bằng matplotlib vào `img/`.
  - `build.js`: dựng `raw.docx` bằng thư viện npm `docx`.
  - `post.py`: chèn công thức Word (OMML) có đánh số (x.y) căn phải, xuất `out.docx`.
- Thứ tự build: `python eqs.py` → `python figs.py` → `node build.js` → `python post.py`.
  - Cần: Node (npm `docx`, `image-size`), pandoc, Python (matplotlib, numpy).
- **Sửa trong mã nguồn rồi build lại.** Không sửa tay file docx.
- Bản cuối lưu thành `Claude outputs/De_an_thac_si_LogRCA_v2.docx`. Giữ nguyên bản cũ.

**Nguồn số liệu duy nhất** (mọi con số trong đề án phải truy được về đây):
- `experiments/logrca-product-freeze-20261209/FINAL_RESULTS.md`, `SELECTION.md`, `FREEZE.json`.
- `experiments/logrca-gated-20261209/STEP_GATED_SUMMARY.md`.
- `experiments/logrca-fusion-dense-20261209/STEP3_SUMMARY.md`.
- `experiments/logrca-base-dense-20261209/STEP2_SUMMARY.md`.
- `experiments/gatv2-rw-fusion-20261208/STEP1_*.md`.
- `runs/rcaeval-v2/depth-audit/SUMMARY.md`.
- `PERF.md`.
- Nếu đã có: `E_SUMMARY.md` (tinh chỉnh GNN-P, GNN0) và các ảnh `docs/screenshots/wb_*.png` (giao diện Workbench mới).
- Nếu đã có: `G_SUMMARY.md` (T4 – đề xuất xử lý). Khi đó:
  - Thêm một mục ở Chương 3: thiết kế T4a (suy họ lỗi từ z-score tại gốc), T4b (ghép đề xuất từ playbook theo mức tin cậy), và vai trò của LLM (chỉ diễn đạt, có bộ kiểm tra chống bịa).
  - Thêm một mục ở Chương 4: kết quả T4a, tỷ lệ vi phạm của LLM, và một ví dụ đề xuất đầy đủ kèm ảnh chụp.
  - Thêm T4 vào bảng tên nhiệm vụ.

**Không dùng** báo cáo cũ `docs/paper/final-submission/LogRCA_Report_VI_Final.*`. Báo cáo này đã lỗi thời và có số liệu mâu thuẫn.

## 2. Việc 1 – Công thức: đúng với mã, đẹp và dễ hiểu

### 2.1. Đối chiếu với mã nguồn
Với **mỗi** công thức trong `eqs.py`, tìm đoạn mã hiện thực nó trong repo và kiểm tra ký hiệu, chuẩn hóa, hướng cạnh, có hay không có self-loop, cách tính trọng số. Lập bảng `docs/thesis_src/EQ_AUDIT.md` gồm: số công thức | file:dòng trong mã | khớp / sửa gì.

Các điểm cần soi kỹ:
- **(1.1)–(1.3) GATv2:** đúng biến thể trong thư viện đang dùng không? Có self-loop không? Có W_R h_i tách riêng không? Nhiều head thì ghép (concat) hay lấy trung bình?
- **(3.5) Cạnh nhiều loại:** quan hệ r đi vào qua W_E·r, hay mỗi loại có W_L^(r) riêng? Viết đúng một cách, theo mã.
- **(3.4) PPR:** α = 0,15 là xác suất quay về hay xác suất đi tiếp? Ma trận đi hai chiều P_β được tạo thế nào? β là gì?
- **(3.8) P1:**
  - Chuẩn hóa z theo fold hay toàn cục?
  - Trọng số học bằng gì (LR trên OOF, grid search…)?
  - Có ràng buộc w ≥ 0 hay tổng bằng 1 không?
  - Tập nguồn M thật sự là gì cho từng nhiệm vụ?
- **(3.9) Dense:** số nơ-ron ẩn, hàm kích hoạt, dropout, loss.
- **(3.11) Ngưỡng:** mã chọn γ nhỏ nhất đạt 0,70, hay chọn γ cho coverage lớn nhất? Fit trên phần fit, chấm trên val.
- **Còn thiếu, cần bổ sung:**
  - Hiệu chỉnh nhiệt độ p = softmax(z/T) và cách tìm T.
  - Công thức ECE.
  - Công thức G1, G2, G3 đầy đủ. Hiện chỉ có `u_gate`.
  - Công thức z-score telemetry.
  - Công thức chuẩn hóa logit dùng trong P1.
- Các công thức chưa có số (`u_res`, `u_gate`) phải được đánh số. Đánh số lại liên tục theo chương.
- Công thức lý thuyết không dùng trong hệ thống cuối, ví dụ node2vec (1.5): giữ ngắn, ghi rõ "chỉ để so sánh", hoặc bỏ.

### 2.2. Trình bày
- Mọi công thức là **công thức Word thật** (OMML, sửa được), căn giữa, số (x.y) căn phải. Không viết công thức thành chữ thường.
- **Kiểm tra hiển thị trong Microsoft Word thật** (LibreOffice không hiển thị đúng OMML). Mở file bằng Word, chụp vài trang có công thức để kiểm tra.
  - Nếu Word hiển thị lỗi: dựng công thức thành ảnh PNG 300 dpi (LaTeX hoặc matplotlib mathtext), font khớp Times, chiều cao dòng cân với chữ 13pt, và vẫn giữ số (x.y) căn phải.
- Công thức dài thì tách dòng hoặc định nghĩa phần phụ trước. Không để công thức tràn lề.
- **Sau mỗi công thức** có đủ ba phần, theo thứ tự:
  1. "trong đó:" giải thích **từng** ký hiệu một lần, ngắn gọn.
  2. Một câu ý nghĩa bằng lời thường. Ví dụ: "Nói cách khác, mỗi dịch vụ lắng nghe hàng xóm của mình, nhưng nghe kỹ hơn những hàng xóm đang có dấu hiệu bất thường."
  3. Với các công thức cốt lõi (GATv2 attention, PPR, P1, Dense, hiệu chỉnh nhiệt độ, ngưỡng abstain): **một ví dụ số nhỏ tính tay**, ví dụ 3–4 dịch vụ với điểm cụ thể, đi từng bước tới kết quả. Ví dụ phải nhất quán với hình minh họa ở Việc 2.
- Ký hiệu thống nhất toàn đề án. Ví dụ: h là vector nút, z là logit, s là điểm sau kết hợp, c là độ tin cậy, γ là ngưỡng, T là nhiệt độ. Lập bảng ký hiệu đặt sau danh mục chữ viết tắt.

## 3. Việc 2 – Minh họa cách các mạng xử lý dữ liệu
Mỗi mạng hoặc kỹ thuật cần **một hình cho thấy dữ liệu đi qua nó như thế nào**, không chỉ hộp và mũi tên. Vẽ bằng matplotlib (hoặc graphviz) trong `figs.py`.

Phong cách chung:
- Font Times hoặc DejaVu Serif. Chữ trong hình tối thiểu 9pt khi in.
- Dùng cùng một bảng màu xuyên suốt:
  - Đỏ: gốc lỗi.
  - Cam: bị ảnh hưởng.
  - Xanh dương: bình thường.
  - Xám: không có dữ liệu.
- Mỗi hình dùng **cùng một đồ thị dịch vụ ví dụ** (khoảng 6–8 dịch vụ, ví dụ frontend → cart → redis…). Người đọc nhờ vậy theo một câu chuyện xuyên suốt.
- Chú thích hình đặt dưới hình. Văn bản phải nhắc tới hình trước khi hình xuất hiện.

Danh sách hình cần có (giữ các hình tốt hiện có, thay hình yếu):

| # | Hình | Nội dung cần thể hiện | Chương |
|---|---|---|---|
| 1 | Từ sự cố tới đồ thị (DKG) | Log, trace, metric của một sự cố → nút, cạnh có hướng, nhiều loại → thời điểm cắt t_c (cạnh sau t_c bị loại, vẽ mờ) | 3 |
| 2 | MLP baseline xử lý một nút | Vector đặc trưng của một dịch vụ (z-score, RWPE, PPR…) → các lớp ẩn → logit. Nhấn mạnh: **chỉ nhìn chính nó**, không hỏi hàng xóm | 3 |
| 3 | Một bước truyền tin GATv2 | Nút đích ở giữa, các hàng xóm, độ dày mũi tên = α_ji; tính e_ji → softmax → α → tổng có trọng số → h_i'. Kèm số ví dụ khớp ví dụ ở Việc 1 | 1 hoặc 3 |
| 4 | GAT và GATv2 | Attention tĩnh và động: cùng một tập hàng xóm, GAT xếp hạng hàng xóm giống nhau cho mọi nút đích, GATv2 thì không | 1 |
| 5 | Khối GATv2 FULL | Cạnh có hướng nhiều loại → GATv2 → LayerNorm → GELU → cộng residual; lặp L lớp; Jumping Knowledge gom các lớp; nút ảo nối mọi nút | 3 |
| 6 | Random walk trước và sau khi sửa | Walk cũ dừng sau 0,31–0,60 bước, walk mới đi 4,88–11,14 bước, trên cùng đồ thị. Có thể giữ hình `walk_truoc_sau.png` nếu đúng | 3 |
| 7 | PPR theo ứng viên, hai chiều | Bắt đầu từ một dịch vụ ứng viên, xác suất quay về α = 0,15; tô đậm nhạt theo xác suất dừng; đi xuôi và ngược chiều cạnh | 3 |
| 8 | RWPE | Xác suất quay về chính nút sau k = 1..16 bước, vẽ heatmap hoặc đường cho 3 nút có vai trò khác nhau (entry, hub, leaf). Cho thấy RWPE "nhận diện vị trí" của nút | 3 |
| 9 | Toàn bộ luồng của một ứng viên | DKG → đặc trưng → (MLP, GATv2 FULL, RF, max_z) → 4 logit → P1 → hiệu chỉnh T → so với γ → trả lời hoặc từ chối | 3 |
| 10 | P1 tính tay | 4 nguồn × 4 dịch vụ: logit gốc → chuẩn hóa → nhân trọng số → cộng → xếp hạng. Bảng số đặt ngay trong hình | 3 |
| 11 | P3-Dense | Ghép logit → lớp ẩn (ReLU) → đầu ra. Đặt cạnh P1 để so sánh: P1 cộng tuyến tính, dễ giải thích; Dense học tương tác, linh hoạt hơn nhưng dễ quá khớp | 3 |
| 12 | Gated fusion G1, G2, G3 | G1 một trọng số chung, G2 mỗi nút một cổng, G3 hỗn hợp chuyên gia. Giữ `g2_histogram.png` ở Chương 4 | 3 |
| 13 | Hiệu chỉnh và từ chối | Biểu đồ độ tin cậy (reliability diagram) trước/sau hiệu chỉnh T, và đường risk–coverage có vạch 0,70 và điểm γ được chọn. **Vẽ từ dữ liệu thật** trong các file CAL đã lưu | 3 hoặc 4 |
| 14 | Sơ đồ kiểm định chéo | 3 fold giữ riêng hệ thống (OB, SS, TT) và 11 fold giữ riêng loại lỗi; phần fit và val; nói vì sao bỏ "holdout" (trùng 735/735) | 4 |
| 15 | Kết quả chính | Cột Hit@1 GNN2: GATv2 cũ, RF_full, GATv2 FULL, P1, P3-Dense trên hai trục, có thanh sai số CI | 4 |
| 16 | Ablation | Mất bao nhiêu khi bỏ toàn bộ đặc trưng RW, bỏ JK, bỏ nút ảo, bỏ cạnh | 4 |
| 17 | Bảng sản phẩm dạng hình | Mỗi nhiệm vụ một điểm (coverage, accuracy), vạch 0,70 | 4 |
| 18 | Một sự cố thật đi qua ứng dụng | Ảnh chụp Workbench (`wb_*.png`): nhập → DKG tô màu → xếp hạng → thẻ tin cậy. Thiếu ảnh thì để `@PENDING` | 4 |

Mọi hình vẽ từ kết quả (13, 15, 16, 17) phải đọc số từ file kết quả trong repo, không gõ tay. Ghi đường dẫn nguồn trong `figs.py`.

## 4. Việc 3 – Viết lại cho có hồn, không robot

### 4.1. Khung kể cho mỗi kỹ thuật (Chương 3)
Mỗi kỹ thuật chính (DKG có thời điểm cắt, random walk đủ sâu, PPR, RWPE, MLP baseline, GATv2 FULL, P1, P3-Dense, gated fusion, hiệu chỉnh và từ chối) viết theo mạch:
1. **Vấn đề:** cách cũ vấp ở đâu, có ví dụ cụ thể. Ví dụ: "walk cũ trung bình chỉ đi được chưa tới một bước, tức gần như không rời khỏi nút xuất phát".
2. **Ý tưởng:** một câu trực giác, có thể dùng so sánh đời thường. Ví dụ: PPR giống thả một người đi dạo từ dịch vụ nghi vấn, thỉnh thoảng quay về điểm xuất phát; nơi người đó hay ghé là nơi liên quan nhất.
3. **Cách làm:** công thức, hình và ví dụ số.
4. **Vì sao tốt hơn (ưu điểm):** nói rõ lợi ích cho bài toán RCA, không nói chung chung.
5. **Bằng chứng:** 1–2 con số then chốt trong câu văn. Số đầy đủ để ở Chương 4.
6. **Cái giá hoặc giới hạn:** một câu trung thực.

### 4.2. Hành trình "làm thế nào để đạt được"
Hội đồng đánh giá cao quá trình. Ở Chương 2 (cuối) và Chương 3 (đầu), kể ngắn gọn chuỗi quyết định:
- Đo độ sâu cần thiết (K* = 2).
- Phát hiện walk cũ bị cắt.
- Sửa walk.
- Thêm RWPE và PPR.
- Nâng GATv2 lên FULL.
- Kết hợp logit theo định hướng của thầy hướng dẫn (P0–P3).
- P2 bị chặn, kèm lý do.
- Thử gated fusion.
- Hiệu chỉnh và từ chối để đạt ngưỡng tin cậy 70%.
- Phát hiện "holdout" trùng 735/735 và chuyển sang kiểm định chéo một cách trung thực.

Mỗi bước nói: thấy gì → quyết định gì → kết quả ra sao. Không giấu các thử nghiệm thất bại: nói ngắn gọn rằng chúng giúp loại trừ hướng sai. Nên làm sơ đồ dòng thời gian (hình bổ sung, tùy chọn).

### 4.3. Bảng số liệu
- Trước mỗi bảng: một câu nói bảng dùng để trả lời câu hỏi nào.
- Sau mỗi bảng: đoạn "**Đọc bảng:**" 2–4 câu nêu điều quan trọng nhất, so sánh nổi bật và ý nghĩa thực tế. Ví dụ: "Cứ 100 sự cố, hệ thống chỉ ra đúng dịch vụ gốc ở vị trí đầu tiên khoảng 86 lần và chỉ từ chối chưa tới 1 lần".
- Bỏ bớt bảng chỉ lặp số. Gộp bảng nhỏ. Số phụ chuyển vào ghi chú.
- Mỗi chương tối đa khoảng 1 bảng trên 2 trang. Phần còn lại là văn và hình.

### 4.4. Giọng văn
- Tiếng Việt học thuật nhưng tự nhiên: câu chủ động, mỗi câu một ý, đoạn 3–6 câu.
- Tránh liệt kê số liên tiếp trong một câu. Tránh chuỗi gạch đầu dòng dài thay cho lập luận.
- Thuật ngữ tiếng Anh: lần đầu viết tiếng Việt kèm tiếng Anh trong ngoặc, sau đó dùng thống nhất.
- Giữ các hộp `@NOTE` "Hiểu đơn giản". Thêm hộp NOTE cho P1, Dense và hiệu chỉnh/từ chối nếu chưa có.
- Ví dụ:
  - **Robot (tránh):** "P1 GNN2 đạt 0,8607/0,8814, Δ +0,0291 CI [0,0154; 0,0440], +0,0138 [0,0065; 0,0248]."
  - **Tốt:** "Khi gộp bốn nguồn điểm theo P1, tỷ lệ đặt đúng dịch vụ gốc lên đầu tăng lên khoảng 86% khi gặp loại lỗi mới và 88% khi gặp hệ thống mới. Mức tăng so với mô hình mạnh nhất đơn lẻ (RF) nhỏ, khoảng 1,4–2,9 điểm phần trăm, nhưng khoảng tin cậy nằm hẳn trên 0, nghĩa là cải thiện ổn định chứ không do may mắn (Bảng 4.x)."

### 4.5. Nêu ưu điểm thẳng thắn
Phần **Đóng góp** (Mở đầu, cuối Chương 3, Kết luận) nêu rõ những điểm mạnh dưới đây, mỗi điểm một câu "vì sao quan trọng":
- Sửa random walk để thật sự "đủ sâu". Bằng chứng: bỏ toàn bộ đặc trưng random walk làm Hit@1 giảm 0,041 và 0,067. **Cấu trúc đồ thị có giá trị**, thể hiện qua các đặc trưng này.
- GATv2 FULL vượt GATv2 cũ khoảng 0,10 Hit@1.
- Áp dụng đầy đủ khung kết hợp logit của thầy hướng dẫn; P1 là cách vừa tốt nhất vừa dễ giải thích (thấy được nguồn nào đóng góp bao nhiêu).
- Sản phẩm biết **từ chối khi không chắc**: các nhiệm vụ chính đạt ≥ 70% đúng trên ca được trả lời, với coverage gần 100%.
- Quy trình kiểm định nghiêm: đăng ký trước, SHA-256, đối chứng bỏ cạnh, tự phát hiện và xử lý trung thực việc trùng dữ liệu.
- Chạy được trên CPU, dưới 0,1 giây cho P1.

### 4.6. Trung thực (bắt buộc giữ)
- Mọi kết quả RCAEval là "development – kiểm định chéo". Không gọi là "kiểm tra độc lập" hay "holdout".
- Đối chứng bỏ cạnh cho thấy **giá trị riêng của bước truyền tin GATv2 chưa được chứng minh** khi đã có fusion. Viết thẳng, nhưng theo hướng xây dựng: đồ thị có giá trị qua random walk; truyền tin là hướng cần nghiên cứu thêm.
- GNN-P đang dùng max_z (baseline thống kê). GNN0 dùng luật, trả lời 58%. Nếu đã có `E_SUMMARY.md` thì cập nhật theo kết quả.
- GNN3-LLM: hướng phát triển, chưa làm.

## 4b. Việc 3b – Đặt tên nhiệm vụ theo chức năng và giải thích vì sao chọn max_z

### Đổi tên nhiệm vụ trong toàn đề án
Tên cũ GNN0/GNN1/GNN2/GNN-P ngụ ý cả bốn nhiệm vụ đều dùng mạng nơ-ron đồ thị. Thực tế T0 dùng luật và TP dùng max_z (thống kê). Gọi các nhiệm vụ này là "GNN" sẽ bị hội đồng hỏi, nên **đặt tên nhiệm vụ theo chức năng, không theo phương pháp**:

| Tên mới (dùng trong đề án) | Tên mã cũ (chỉ nhắc một lần) | Phương pháp sản phẩm |
|---|---|---|
| T0 – Nhận diện vai trò dịch vụ | GNN0 | Bộ phân giải theo luật; học máy chỉ gợi ý |
| T1 – Phát hiện lỗi | GNN1 | P1 (GATv2 FULL + MLP + RF + max_z) |
| T2 – Xếp hạng nguyên nhân gốc | GNN2 | P1 (GATv2 FULL + MLP + RF + max_z) |
| TP – Dự báo lan truyền ảnh hưởng | GNN-P | max_z sớm; GATv2 để so sánh |
| T3 – Giải thích bằng LLM | GNN3 | Hướng phát triển, chưa làm |

- Thay toàn bộ "GNN0/GNN1/GNN2/GNN-P" trong văn bản, bảng, hình và chú thích bằng tên mới.
- Đặt bảng tương ứng trên ở Chương 3 (phần tổng quan giải pháp), kèm một câu: "Tên mã GNNx là tên thiết kế ban đầu, khi dự kiến cả bốn nhiệm vụ đều dùng GNN; sau đánh giá, phương pháp được chọn cho từng nhiệm vụ theo quy tắc ở mục 3.7.3."
- Giải thích rõ: hệ thống vẫn là hệ thống dựa trên GNN, vì hai nhiệm vụ cốt lõi T1 và T2 dùng GATv2 FULL trong P1. Nhưng đề án không ép dùng GNN ở nơi một phương pháp đơn giản hơn tốt hơn.
- Tên đề tài giữ nguyên.

### Thêm mục mới ở Chương 4: "Vì sao TP dùng max_z thay vì GNN"
Viết theo mạch kể (Việc 3), khoảng 1,5–2 trang, đọc số từ `experiments/logrca-prompt-e-20261209/E_SUMMARY.md` và `SELECTION.md`:
1. **max_z là gì:** z-score của từng chỉ số so với mức bình thường, lấy giá trị lớn nhất trên các chỉ số trong giai đoạn sớm của sự cố. Có công thức đánh số và ví dụ số nhỏ.
2. **Lần chọn thứ nhất (Prompt C):** max_z có AP cao nhất (0,9565, SD 0), nhỉnh hơn P3-Dense (0,9520) và RF (0,9476).
3. **Lần thử thứ hai (Prompt E), dùng GNN có điều kiện theo gốc dự đoán:**
   - Bảng chính gồm max_z, E1-GATv2, E2-P1 và GATv2 bỏ cạnh, mỗi dòng ghi accuracy/coverage trên hai trục và coverage của Sock Shop.
   - Đọc từ E_SUMMARY.md. Ghi CI trong bảng hoặc chú thích.
   - Thêm một hình phân tán: trục x là coverage, trục y là accuracy, vạch 0,70 và vạch 0,85; mỗi phương pháp một điểm.
4. **Đọc kết quả:**
   - GNN chính xác hơn (khoảng 87% so với 78–80%) nhưng chỉ trả lời khoảng một nửa số cặp. Với người vận hành, bỏ trống một nửa câu hỏi kém hữu ích hơn trả lời đủ với độ chính xác khoảng 80%.
   - Bản bỏ cạnh còn tốt hơn bản có cạnh. Lợi ích đến từ đặc trưng telemetry và đặc trưng theo gốc, không từ truyền tin trên cạnh. Điều này khớp với kết quả Bước 0: đồ thị RCAEval của OB và TT có trung vị 0 cạnh.
   - Đối chứng gốc ngẫu nhiên chưa cho lợi ích nhất quán của gốc P1.
5. **Quyết định:** theo quy tắc đã đăng ký trước (accuracy ≥ 0,70 và coverage ≥ 0,85 trên cả hai trục, không fold hệ thống nào coverage bằng 0), không ứng viên nào thay được max_z. Không đổi quy tắc sau khi thấy kết quả.
6. **Ưu điểm của max_z trong vai trò sản phẩm:** đơn giản, ổn định (SD 0 giữa seed), giải thích được ("dịch vụ này đang lệch 5 lần mức bình thường"), chạy rất nhanh.
7. **Giới hạn:** Sock Shop bị từ chối toàn bộ 45/45 cặp có nhãn do hiệu chỉnh. Hướng phát triển:
   - Thu trace đầy đủ hơn để đồ thị có cạnh thật.
   - Đăng ký trước một cách kết hợp "GATv2 khi đủ tin cậy, max_z khi không", rồi kiểm định riêng.

Làm tương tự, ngắn hơn (khoảng nửa trang), cho T0: luật đạt 100% trên 58,43% dịch vụ; R2-GATv2 chỉ tăng coverage 0,75 điểm, dưới mức 10 điểm yêu cầu; 89 ca có nhãn là quá ít để học máy vượt luật.

Bổ sung câu hỏi "Sao gọi là hệ thống GNN mà TP lại dùng max_z?" vào danh sách câu hỏi dự kiến của hội đồng trong báo cáo cuối (mục 6), kèm câu trả lời ngắn.

## 4c. Việc 3c – Vì sao cần dữ liệu tự thu ngoài RCAEval

Mục 2.3 hiện chỉ liệt kê dữ liệu, chưa nói **vì sao** dự án phải tự thu thêm COHORT-26 và Corpus B. Viết thêm mục **"2.3.x. Giới hạn của RCAEval và vai trò của dữ liệu tự thu"** (khoảng 1–1,5 trang) đặt sau mục RCAEval, theo mạch kể (Việc 3). Văn phong tôn trọng: RCAEval là benchmark công khai có giá trị, nhưng **chưa đủ cho các bài toán của đề án**, không phải "dữ liệu kém".

Kiểm tra từng ý dưới đây với `DECISIONS.md`, `PROJECT_STATE.md` và `runs/rcaeval-v2/depth-audit/SUMMARY.md`. Chỉ giữ ý có nguồn. Ý nào không xác nhận được thì bỏ.

| Giới hạn của RCAEval với đề án | Hệ quả | Dữ liệu bù đắp | Giới hạn còn lại của dữ liệu bù |
|---|---|---|---|
| Không có nhãn loại thực thể (Deployment, Pod, Certificate…); đối tượng metric chỉ là bản ghi theo lần thu, không phải thực thể đã phân giải | Không huấn luyện được T0 | COHORT-26R / 26R2: lịch sử thực thể và 540 repository | Cạnh do bộ sinh sandbox tạo, chưa kiểm chứng trên dữ liệu thật; khi giữ riêng repository, độ chính xác chỉ khoảng 26% |
| Không có nhãn ảnh hưởng/lan truyền đã xác minh (105 mục tiêu yếu, chưa xác minh) | Khó đánh giá TP | Corpus B: ảnh hưởng đo sau thời điểm cắt | Quy mô nhỏ (168 sự cố, 5 họ), cụm Kubernetes một nút |
| Đồ thị thưa: OB và TT có trung vị 0 cạnh trong DKG | GNN ít thông tin để truyền tin | Corpus B: cạnh phụ thuộc lấy từ đặc tả và collector, tạo trước khi tiêm lỗi | Cạnh từ đặc tả có thể khác lưu lượng thật |
| Loại lỗi chủ yếu là tài nguyên/mạng do tiêm (CPU, bộ nhớ, đĩa, độ trễ, mất gói, socket); nhãn gốc và loại lỗi lấy từ thông tin tiêm lỗi, chưa xác minh độc lập | Chưa phản ánh lỗi vận hành như cấu hình, chứng chỉ TLS, nhân chứng giả | Corpus B: các họ lỗi cấu hình, TLS, decoy (v5 là tầng khó) | Kịch bản do dự án thiết kế |
| Chỉ 3 hệ thống | Kiểm định giữ riêng hệ thống chỉ có 3 fold, khoảng tin cậy rộng | Thêm họ sự cố ở Corpus B để kiểm độ ổn định (LOFO) | Holdout Corpus B đã mở trước đây, chỉ dùng làm tham chiếu lịch sử |

Đoạn văn cần nói rõ ba điều:
1. **Mỗi bộ dữ liệu trả lời một câu hỏi khác nhau.**
   - RCAEval: so sánh công bằng với cộng đồng, và là nguồn số liệu chính cho T1, T2 và sản phẩm.
   - COHORT-26: bài toán nhận diện thực thể (T0).
   - Corpus B: kịch bản lỗi gần vận hành hơn và kiểm tra độ ổn định.
2. **Không dùng dữ liệu tự thu để "đẹp hóa" kết quả.** Bảng sản phẩm chính vẫn lấy từ RCAEval. Corpus B chỉ dùng kiểm tra độ ổn định (ví dụ SD giữa seed của T2 P1 = 0,075).
3. **Dữ liệu tự thu cũng có giới hạn riêng** (cột cuối bảng). Đây là lý do hướng phát triển ưu tiên thu dữ liệu thật: trace đầy đủ, nhiều hệ thống hơn, nhãn ảnh hưởng xác minh độc lập.

- Thêm hộp `@NOTE`: "Hiểu đơn giản: RCAEval giống một bộ đề thi chuẩn để so điểm với người khác, nhưng đề không có một số dạng bài mà đề án cần, nên dự án tự soạn thêm đề luyện cho các dạng đó."
- Mục 2.5 (nguyên nhân hạn chế) và Kết luận (hướng phát triển) phải nhắc lại ý "nút thắt chủ yếu nằm ở dữ liệu", nhất quán với mục này.

## 5. Việc 4 – Kiểm tra trước khi giao
1. Mỗi con số trong văn bản và bảng có trong `docs/thesis_src/NUMBERS_CHECK.md`: số | vị trí trong đề án | file nguồn:dòng. Không có số nào thiếu nguồn.
2. `EQ_AUDIT.md` hoàn tất. Không còn công thức "chưa đối chiếu".
3. Mỗi hình và bảng được nhắc tới trong văn bản trước khi xuất hiện. Đánh số liên tục. Danh mục hình, danh mục bảng và mục lục cập nhật được bằng F9 trong Word.
4. Mở bằng Word, xuất PDF, kiểm tra ít nhất: một trang công thức Chương 1, các trang P1/Dense, các trang hình mạng, và bảng sản phẩm. Lưu ảnh kiểm tra trong `docs/thesis_src/check/`.
5. Đọc lại một lượt chỉ để tìm câu "robot": chuỗi số dài, câu không động từ, gạch đầu dòng thay lập luận. Viết lại các câu đó.
6. Định dạng giữ nguyên chuẩn hiện có:
   - A4, Times New Roman 13pt, giãn dòng 1,5.
   - Lề trái 3 cm, các lề còn lại 2 cm.
   - Phần đầu đánh số trang La Mã, phần thân đánh số Ả Rập.
   - Không có phụ lục.
   Độ dài mục tiêu 65–80 trang.

## 6. Báo cáo khi xong
- Đường dẫn file `De_an_thac_si_LogRCA_v2.docx` và bản PDF.
- Danh sách công thức đã sửa (trước → sau, lý do).
- Danh sách hình mới hoặc thay thế.
- Các chỗ còn `@PENDING` và cần gì để hoàn tất.
- Các điểm nội dung bạn thấy còn yếu hoặc có thể bị hội đồng hỏi, kèm gợi ý trả lời ngắn.
