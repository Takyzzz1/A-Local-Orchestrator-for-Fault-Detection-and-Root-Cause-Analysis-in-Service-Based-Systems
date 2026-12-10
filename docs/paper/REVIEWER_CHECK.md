# Tự phản biện bản nộp LogRCA

Các mã nguồn có đường dẫn và SHA-256 trong [chỉ mục](tables/sources_sha256.csv). Các bảng điểm dùng [sổ số liệu](tables/number_ledger.csv).

1. **Đây có phải nhãn sự cố đã được xác nhận?** Nhãn phản ánh pha tiêm lỗi. Có 0 nhãn do người duyệt độc lập. Agreement 41,4% [34,3–48,7] đến từ pilot rubric do mô hình thực hiện. Xem Phương pháp dữ liệu và snapshot báo cáo.
2. **Tại sao dùng hai giao thức chia?** Key giảm giao giữa nhóm liên quan. LOFO giữ nguyên họ, đồng thời loại key giao khỏi phần fit. GNN0 audit có macro-F1 0,403 ở lượt key đầu và 0,206 ở LOFO. Xem [kết quả CV](tables/main_cv.csv).
3. **Graph có học cách nối đúng thực thể?** Full và xáo giữ bậc đạt 0,176 và 0,175 ở LOFO. CI chênh [−0,003, 0,002] chứa 0. Xáo đổi đầu mút trên một phần dòng, nên mức độ phân biệt bị giới hạn. Xem [ablation DKG](tables/gnn0_ablation.csv).
4. **GNN1 có phát hiện được lỗi từ telemetry đích?** Bản chỉ telemetry của v1 đạt AUC 0,540 LOFO, dưới RF phi ngữ nghĩa 0,647. Trong ablation, bỏ joint probe làm AUC giảm từ 0,841 xuống 0,750. Xem [ablation context](tables/gnn1_ablation.csv).
5. **Prior của GNN2 có dùng nhãn root của fold giữ lại?** Prior fit từ incident trong phần Train. GNN2-I v1 đạt Hit@1 0,300 so với 0,403 của prior điều kiện trên cùng 227 incident. CI ghép cặp [−0,172, −0,032]. Xem [prior](tables/root_priors.csv).
6. **Hybrid 0,808 có phải hiệu quả của mô hình học?** Resolver đọc bằng chứng nguồn và phủ 1.023/1.508 dòng. CI hybrid LOFO [0,753, 0,861]. Bảng chéo ghi rõ các ô dùng luật, fallback hoặc abstain. Xem [hybrid](tables/hybrid.csv).
7. **relation-V3 có hợp lệ nếu không có nhãn láng giềng tại inference?** Giáo viên dự đoán ngoài fold và giữ key riêng. Macro-F1 tăng 0,055 LOFO, xáo mất 87% mức tăng. Hybrid relation-V3 giảm 0,094 nên vẫn giữ hybrid cũ. Xem [bảng quan hệ](tables/relations.csv).
8. **Có chọn checkpoint sau khi thấy Test-fresh-2?** Điểm v1 và audit đều từ checkpoint khóa trước. Ví dụ GNN2 Hit@1 0,480 và 0,240 trên 50 incident. Các điểm đó chỉ là đối chiếu khóa. Xem [Test-fresh-2](tables/fresh2.csv).
9. **Có thể tin các khoảng CI lịch sử?** Chín khoảng macro-F1 vi phạm bị rút do không có dự đoán theo dòng để tính lại. Test-fresh-2 dùng lớp cố định và kiểm tra điểm nằm trong khoảng. Xem Mục 8 và chỉ mục audit.
10. **Baseline có được cấp ngân sách tương xứng và kết quả có suy rộng được?** Audit ghi 36 ứng viên cho mỗi thuật toán và outer fold có đối chiếu, với RF và MLP tìm riêng. Test-fresh-2 đổi bundle nhưng dùng cùng bộ sinh. GNN3 bị chặn, hiệu quả end-to-end chưa ước lượng được. Xem Mục 6, Mục 9 và [inventory nguồn](tables/sources_sha256.csv).


## Kiểm tra bản điều chỉnh

- Dữ liệu chính là COHORT-26, 1.508 dòng development từ một bộ sinh sandbox. Manifest gốc và manifest split v2 ghi hai cách chia khác nhau của cùng 1.400 dòng. Ba Test chỉ tham chiếu.
- GNN-P có 229 incident và 10 họ. L2 AP 0,339, xáo cạnh 0,340, bỏ cạnh 0,357. Không quy mức tăng cho truyền thông điệp. Predicted-root chưa ước lượng được vì cutoff không khớp. GNN3 hành động: BLOCKED.
- B1–B3 chưa có báo cáo ghép cặp đầy đủ tại lần xuất này. Không đưa điểm fold rời vào bản thảo.
- Kiểm tra 354 ô ledger, 145 khoảng in trong bài, 229 dòng incident và 100 dòng mô hình theo họ. Cả 374 SHA-256 bảo vệ khớp.


## Kiểm tra nhãn và giới hạn giao diện

Ứng dụng minh họa pipeline và cổng tương thích. Mô hình học chỉ chạy khi đầu vào đủ đặc trưng sandbox.

- Đã mở 14 mục Trung tâm điều hành và ba mục E2E-V3. Ảnh E01–E19 và bảng ánh xạ nằm ở chương 11 và Phụ lục E.
- Báo cáo sự cố và registry của Mô hình & đánh giá được ghi NOT AVAILABLE. Phân tích ảnh hưởng có baseline API và khung hiển thị giới hạn.
- [Chỉ mục ảnh và SHA-256](figures/app/menu-image-index.csv).
- PDF xuất trực tiếp từ DOCX có 78 trang. Mục lục tự động có số trang, kiểm tra toàn bộ bản render không phát hiện trang trống, tràn lề hoặc sai số trang.
- Đối chiếu 14 nhãn menu có 0 lệch giữa ảnh chụp, Markdown và Word. Ba nhãn E2E-V3 khớp các mục tương ứng.
- Pytest có 218 đạt và 5 lỗi thu thập lịch sử. 374 SHA-256 bảo vệ khớp, gồm các mốc giữ cố định của ba tập Test.


## Đối chứng B8, hybrid LOFO và GNN-P v2

- PDF xuất trực tiếp từ DOCX có 81 trang. Mục lục, lề, số trang và 19 ảnh REPLAY/DEMO đã được kiểm tra.
- Kiểm chứng 522 mục ledger, 374 SHA-256 bảo vệ và 0 lệch nhãn menu.
- B2 chỉ kết luận trong topology sandbox. B3 ghi như thăm dò. B8 có đối chứng cùng ngân sách và hybrid có bảng hai nhân hai. A2 dùng đồ thị xáo giữ bậc. [Số liệu tổng hợp](../FINAL_RESULTS_2026-12-04.md).


## Hoàn thiện bản thảo COHORT-26

PDF có 82 trang xuất từ DOCX, mục lục và danh mục đã kiểm tra. Không thấy cờ biên tập trong DOCX/PDF. Kiểm chứng 527 mục số liệu, 374 SHA-256 bảo vệ và tên PR0–PR4. Pytest 218 đạt, 5 lỗi thu thập đã biết.

## Bản tái cấu trúc học thuật

- Bản hiện hành có 62 trang, gồm 43 trang từ Giới thiệu đến hết Kết luận, 9 trang phụ lục và 10 trang bìa, tóm tắt, danh mục và tài liệu tham khảo. Chương 7 đi theo RQ1–RQ6. Chương 10 có 8 ảnh chính và Phụ lục E có 11 ảnh bổ sung.
- Kiểm tra 20 phương trình hiển thị có OMML sửa được, 36 hình, 22 bảng, mục lục và hai danh mục với địa chỉ trang thực. Đối chiếu 14 nhãn menu. Xem [VERIFICATION.json](VERIFICATION.json) để xem số từ theo chương và [bảng công thức–mã](supplement/formula-code.csv) để truy nguyên từng biểu thức.
- Đối chiếu 527 mục số liệu, kiểm tra 88 khoảng chứa điểm in và xác nhận 374 SHA-256 bảo vệ, cùng 68 hiện vật được trích. Quyết định B2, B8, hybrid, PR0–PR4 và GNN3 giữ theo bằng chứng đã khóa. Không có phép huấn luyện hay thí nghiệm mới.
- Trace GNN-P theo nút, AP theo họ, các ma trận và ablation có trong [gói bổ trợ](supplement). Kiểm tra tính toàn vẹn theo [SHA256SUMS](SHA256SUMS.txt).
- Pytest có 218 đạt và 5 lỗi thu thập ở `test_dkg_enrichment.py`, `test_gnn3_human_simulation.py`, `test_gnn3_weak.py`, `test_logrca_v23.py` và `test_system_topology_semantics.py`. Số này bằng bản kiểm tra ngay trước lượt tái cấu trúc. Xem [log](rebuild/pytest-academic.log).
- Hàng GNN1 availability-only không có kết quả đồng giao thức để điền. Tác giả vẫn là trường điền tay trên bìa.
