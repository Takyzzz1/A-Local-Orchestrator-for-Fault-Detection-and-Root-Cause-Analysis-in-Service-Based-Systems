# N3 – Đồng bộ bản phát hành với đề án v7

- README mới theo M1–M6, ba câu hỏi nghiên cứu và chuỗi T0 → T1 → T2 → TP → T4 → T3. Thêm kết quả T4a bắt buộc và chọn lọc.
- Bản Word/PDF v7 thay v6. Hai báo cáo Final của hướng cũ đã vắng trong cây GitHub trước N3. Không tìm thấy bản slide xuất trong thư mục đầu ra đã kiểm tra.
- Chuyển nội dung Corpus A/B, v3/v4/v5 và 26R từ README sang docs/history/sandbox_phase.md, có ghi phạm vi lịch sử.
- Chuyển CLEANUP_LIST, DECISIONS, K_SUMMARY, M_SUMMARY, PERF, PROJECT_STATE và release_files vào docs/reports/. Gỡ bản tóm tắt model-improvement-20261205 của hướng cũ vì các nguồn Chương 3/4 của v7 không trỏ tới thư mục này.
- Gỡ runs/ và phần bulk của results/ khỏi cây phát hành. Danh sách tại [N3_REMOVED_PATHS.txt](N3_REMOVED_PATHS.txt). Giữ các bảng tổng hợp và tiền đăng ký nhỏ trong results/summary/. Cây trước N3 có 971.117.813 byte; cây chuẩn bị phát hành xấp xỉ 972,9 MB. Đây là tổng byte của các tệp Git theo dõi, bao gồm tài liệu v7 và hình. Lịch sử commit trước vẫn truy cập được qua Git.
- Di chuyển SPLITS.json sang data/rcaeval-dev/ giữ nguyên SHA-256. Tách fixture 26R cho test và checkpoint A4 cho replay giữ nguyên byte. Test hồi quy A4 kiểm tra parity trên 168 fixture development đầu vào; phép đối chiếu điểm lịch sử với bộ nhãn sandbox nằm ngoài bản kiểm thử phát hành. FREEZE v1 giữ nguyên.
- 99 test pass trên bản chép sạch. GET /v3/, sample replay và selfcheck trả 200. Demo đầy đủ có 20 dịch vụ và 21 cạnh; API xếp payment-db đầu với độ tin cậy 56,37%.
- Kiểm tra các liên kết nội bộ từ README tới đề án v7 PDF/Word, JSON demo, kịch bản demo, ảnh Workbench, kết quả tổng hợp, tư liệu lịch sử, hướng dẫn RCAEval, FREEZE, danh sách fold và SHA-256, CITATION. Không có gh trong môi trường này để cập nhật About/topics.
