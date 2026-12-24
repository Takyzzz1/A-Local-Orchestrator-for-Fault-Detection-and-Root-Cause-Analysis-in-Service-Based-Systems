# Общий протокол сбора данных для микросервисных систем

Процесс состоит из шести шагов: (1) описать систему YAML-конфигурацией, включая namespace, deployment, разрешённые сервисы, нагрузку и PromQL; (2) выполнить preflight и проверить telemetry/exporter; (3) зафиксировать список case ID и SHA-256 preregistration до сбора; (4) для каждого случая сохранить baseline −180…−60 s, normal −60…0 s, fault 0…+60 s и label +61…+181 s с кадрами 15/30 s, применить неизменяемый quality gate; (5) экспортировать только данные до cutoff в data contract FREEZE v1, сохранив маску доступности каждого из семи каналов; (6) после фиксации hash входов/предсказаний открыть sealed labels только scorer и оценить один раз.

| Изменяется на систему | Фиксировано между системами |
|---|---|
| YAML deployment/readiness, service selector/container, load endpoint, PromQL, trace/log endpoint | Временные cửa sổ, 7 channels + missing masks, robust baseline, cutoff, limits ≤128 nodes, gate registry, sealed labels, SHA-256, scorer/FREEZE v1 |

Không có metric channel thì exporter ghi `null`/mask 0; không nội suy hay bịa giá trị. Trace tạo cạnh quan sát chỉ khi span kết thúc trước cutoff; cạnh khai báo được gắn nguồn riêng. Log chỉ là bằng chứng, không vào model. Các gate DELAY/LOSS/MEM/DISK/CPU chưa được đăng ký cho cấu hình hay hệ thống thì loại đó không được dùng cho collection chính thức.

Đoạn dán mục 2.3.4: “Quy trình thu thập được chuẩn hóa thành cấu hình hệ thống và một lõi xử lý dùng chung. Thay đổi giữa các hệ thống chỉ nằm ở manifest/deployment, danh sách service, endpoint tải và ánh xạ metric; cửa sổ thời gian, mặt nạ dữ liệu thiếu, cổng chất lượng, kiểm tra hash và quy tắc niêm phong được giữ cố định. Nhãn chỉ được mở sau khi scorer xác minh toàn bộ hash.”

Đoạn dán Phụ lục: “Mỗi lần áp dụng cho hệ thống mới cần công bố YAML, danh sách ca và checksum trước khi thu. Các ca không đạt gate được lưu lý do và không thay gate hậu nghiệm. Exporter tạo cùng data contract để model đóng băng có thể đọc; trường không quan sát được giữ mask bằng không.”
