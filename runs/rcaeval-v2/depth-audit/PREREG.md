# Bước 0 · Độ sâu và walk lịch sử

Chỉ development: hợp ID fit/val của 14 split RCAEval khóa, 108 JSON trong `results/logrca-t2-v2/dev` và 60 JSON trong `results/logrca-phase4x-v5/dev`. Corpus B kiểm tra cờ dev và cutoff; chỉ băm từng tệp trong hai thư mục dev, không đọc ledger trộn dev và holdout. RCAEval xác minh SHA-256 của split, nhãn ảnh hưởng dev đã có và SEAL; mỗi đồ thị được đối chiếu digest từ SEAL riêng. Kiểm tra SHA-256 mọi input theo `INPUTS.sha256`. Không fit và không mở nhãn niêm phong. 

Đường kính là max đường đi ngắn hữu hạn, theo hướng caller→callee và theo đồ thị bỏ hướng. Ghi riêng mức không tới được. RCAEval gộp nút dương ở ít nhất một trong ba horizon A1, bỏ gốc; nhãn A1 đã giới hạn reachability xuôi nên phân bố không đại diện mọi ảnh hưởng có thể có. Corpus B dùng `impact_by_uid` trong gói dev. Báo cả cặp root–nạn nhân và ca theo khoảng cách lớn nhất tới nạn nhân tới được, với mẫu số hiện rõ. K* là p90 làm tròn lên của khoảng cách theo hướng ở các cặp RCAEval, tối thiểu 1. 

Walk GNN0 dùng đồ thị tổng hợp P2, roster sạch và alias đã khóa. Tái tạo vòng lặp contexts() với 48 walk/nút, tối đa 12 bước, dừng tại nút cụt, ba bộ p/q và seed 1305–1307. Xác nhận tham số và test đồ thị tổng hợp trước khi chạy. Output mới ghi độc quyền tại `runs/rcaeval-v2/depth-audit/` và `experiments/depth-audit/`.
