# Hotel Reservation collection protocol v4.3

**Trạng thái:** protocol preregistered trước khi thu. N = 20 ca hợp lệ tổng cộng, gồm 7 ca v4.1 cũ; tiếp tục đến N=20, hết danh sách tối đa 25 ca, hoặc hết ngân sách — điều kiện nào đến trước. Không đổi gate sau khi xem dữ liệu.

## Hệ thống và ca
Hotel Reservation (DeathStarBench) trên Kubernetes với Prometheus, Jaeger và logs. Mỗi ca tiêm đúng một lỗi vào đúng một dịch vụ. Cửa sổ baseline −180..−60 s; bình thường −60..0 s; sự cố 0..+60 s; nhãn +61..+181 s. Khung 15 s và 30 s. CPU/MEM/DISK bằng stress-ng; DELAY/LOSS bằng tc netem. Danh sách tối đa 25 ca (dịch vụ × lỗi × thứ tự) phải được khóa và SHA-256 trước thu.

## Quality gate và nhãn
Giữ nguyên gate v4.1: CPU effect tối thiểu đã đăng ký, nền không lỗi, spans/edges đủ, dữ liệu đầy đủ. Không hạ gate. Ghi nhãn vào file riêng, mã hóa age; tính SHA-256 ngay sau ghi và giữ khóa giải mã tách biệt. Không đọc nhãn lúc thu.

Bảy ca hợp lệ v4.1 chưa định vị được file nhãn/manifest cục bộ để đối chiếu; không tự tạo lại nhãn. Kết quả cũ chỉ được trích theo commit `60d012c5`; predictions SHA-256 trong kết quả: `2fa6768cde5c63ade6bfafb18b3c0b2da5ca3413a44aae7d81f502e538bec236`. Giữ nhóm 7 ca cũ tách riêng khi báo cáo.

## Preflight và runner
Chạy `collection/preflight.sh` trước ca đầu. Runner tách khỏi SSH, resume/idempotent theo state JSON; case đang chạy dở đánh invalid và tối đa retry một lần. Continue-on-invalid. Mỗi ca đóng gói archive, ghi SHA-256, tải về local bằng retry và xác minh hash trước ca tiếp theo/dọn VM. Ghi timestamp tiêm/gỡ, gate, image và runner commit. Cooldown đến khi baseline phục hồi.

## Dừng
Dừng khi preflight thất bại sau hai lần trên cùng host, số dư không đủ, bất kỳ hash nào không khớp, hoặc hơn 50% ca liên tiếp invalid vì cùng lý do. Ca 08 lỗi BrokenPipe v4.2 chỉ thử lại đúng một lần. Không nạp tiền, không đổi gate. Chấm một lần với FREEZE v1 sau khi đạt stopping rule và xác minh toàn bộ hash; prediction và nhãn giải mã theo thủ tục label-blind.
