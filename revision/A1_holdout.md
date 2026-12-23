# A1. Tập kiểm thử độc lập
Nguồn: `experiments/logrca-test-k8s/freeze-v1-hotel/RESULTS_hotel_v4_1_freeze_v1_freeze_v1.json` và `.md`, commit `60d012c5`; prereg v4.1 SHA-256 `FC89460EED03988DD71053E3FB2F628545B9D8F090C118EEB36493A628335448`. GAIA chỉ trích số đã công bố; amendment hash commit `d49bb77a`, file SHA-256 `35169545569379AD1371D4D571DA41F1981544795EFC16E546304D54A137C588`. Không chấm lại GAIA.

| Tập | n | P1 Hit@1 | P1 Hit@3 | P1 MRR | Đối chứng |
|---|---:|---:|---:|---:|---|
| GAIA MicroSS | 963 | 19,63% | 48,81% | — | max_z 13,91%; random 10,32% Hit@1 |
| Hotel v4.1 | 7 valid; 1 invalid; 17 chưa chạy | 3/7 (42,9%; CI 95% 14,3–71,4%) | 6/7 (85,7%; 57,1–100%) | 0,671 (0,443–0,857) | max_z 2/7, 6/7, MRR 0,556; random theo JSON nguồn |

Đoạn thay mục 4.2/Hình 4.1: “Đánh giá ngoài trên GAIA MicroSS gồm 963 ca cho P1 Hit@1 19,63% và Hit@3 48,81%; max_z đạt Hit@1 13,91%, còn random 10,32%. Trên Hotel v4.1, bảy ca hợp lệ cho P1 Hit@1 3/7, Hit@3 6/7 và MRR 0,671. Kết quả Hotel được trình bày như tập nhỏ bổ sung, không gộp ngầm với GAIA. Một ca invalid và 17 ca chưa chạy được báo riêng.” Hình 4.1 nên thay bằng bảng/biểu đồ hai tập, có n và CI Hotel, chú thích “Hotel n=7; không phải đánh giá 25 ca hoàn tất”.
