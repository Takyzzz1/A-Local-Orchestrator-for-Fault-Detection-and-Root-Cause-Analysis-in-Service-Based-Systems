# Prompt G2 – T4a có giám sát

Development – kiểm định chéo. Đăng ký trước ở commit 72eca7d. Giữ FREEZE v1.

## Kiểm kê kênh

Mỗi ô là số ca có kênh hữu hạn tại gốc / số ca của nhóm. Danh sách mã metric nguyên gốc, ánh xạ G và G2, số ca có cột và số ca có đủ thời điểm nằm trong METRIC_INVENTORY.csv.

| RE | Hệ thống | n | CPU | Bộ nhớ | Đĩa | Độ trễ | Kết nối proxy | Ứng dụng |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RE1 | OB | 125 | 125 | 125 | 0 | 125 | 0 | 11 |
| RE1 | SS | 125 | 125 | 125 | 21 | 125 | 125 | 125 |
| RE1 | TT | 125 | 125 | 125 | 35 | 125 | 0 | 35 |
| RE2 | OB | 90 | 90 | 90 | 59 | 90 | 90 | 90 |
| RE2 | SS | 90 | 90 | 90 | 75 | 90 | 90 | 90 |
| RE2 | TT | 90 | 90 | 90 | 90 | 90 | 90 | 29 |
| RE3 | OB | 30 | 30 | 30 | 1 | 30 | 30 | 27 |
| RE3 | SS | 30 | 30 | 30 | 3 | 30 | 30 | 30 |
| RE3 | TT | 30 | 30 | 30 | 0 | 30 | 30 | 0 |

Trên 735 gốc oracle duy nhất, luật bắt buộc chọn: {'cpu': 186, 'delay': 212, 'memory': 336, 'connection': 1}.
Trong ma trận lịch sử fault_type/oracle, CPU bị đoán thành bộ nhớ 633/882 lượt, đĩa và ứng dụng không được chọn, kết nối được chọn 9 lần nhưng đều sai. “Cột bằng 0” chỉ đúng cho phần trả lời qua cổng hoặc một số cột, không đúng cho mọi ma trận bắt buộc.
Bộ nhớ chạm z=30 trong 474/735 ca, độ trễ trong 599/735 ca. Một số nhóm có nhiều chuỗi metric hơn, trong khi kênh chỉ giữ max và cắt trần. Thứ tự giải hòa còn ưu tiên CPU rồi bộ nhớ. Chưa xác nhận bộ nhớ tăng đơn điệu là nguyên nhân chung.
Không phát hiện lỗi thứ tự channel. Ánh xạ kiểu substring ở luật cũ làm token drop/error đi vào kênh lỗi chung trước khi xét kênh mạng, còn network/socket/bandwidth là proxy gộp. G2 tách các token kết nối ở bộ đặc trưng mới, không thay đổi kết quả luật lịch sử.
RE2 có logts theo dịch vụ và mã template nhưng thiếu severity trong các cột đếm. RE3 có timestamp ns, container_name và message để đếm nhóm log lỗi, chỉ dùng số lượt và số template chuẩn hóa. RE1 giữ thiếu log.

## Accuracy, coverage và CI 95% bootstrap theo ID

| Trục | Gốc | Mô hình | ID | Accuracy bắt buộc | Accuracy chọn lọc | Coverage |
|---|---|---|---:|---:|---:|---:|
| fault_type | oracle | rule | 466 | 28.70% [23.81%, 33.69%] | 50.00% [31.82%, 70.67%] | 5.33% [3.51%, 7.30%] |
| fault_type | oracle | LR | 466 | 76.57% [72.57%, 80.43%] | 96.67% [93.75%, 99.12%] | 13.33% [10.99%, 15.86%] |
| fault_type | oracle | RF | 466 | 74.48% [70.68%, 78.26%] | 97.05% [94.95%, 98.75%] | 15.07% [13.18%, 17.10%] |
| fault_type | P1 | rule | 466 | 27.28% [22.45%, 32.15%] | 60.62% [45.34%, 75.00%] | 4.08% [3.02%, 5.14%] |
| fault_type | P1 | LR | 466 | 74.37% [70.52%, 78.13%] | 98.56% [97.20%, 99.61%] | 11.72% [9.68%, 14.11%] |
| fault_type | P1 | RF | 466 | 73.59% [69.82%, 77.30%] | 96.18% [93.78%, 98.05%] | 14.96% [13.03%, 16.93%] |
| system | oracle | rule | 221 | 38.64% [32.17%, 45.79%] | — | 0.00% [0.00%, 0.00%] |
| system | oracle | LR | 221 | 85.42% [80.97%, 90.00%] | 100.00% [100.00%, 100.00%] | 5.08% [2.77%, 7.67%] |
| system | oracle | RF | 221 | 82.71% [78.11%, 87.29%] | 100.00% [100.00%, 100.00%] | 14.35% [10.38%, 18.80%] |
| system | P1 | rule | 221 | 36.72% [30.21%, 43.80%] | 37.50% [0.00%, 75.00%] | 0.90% [0.22%, 1.81%] |
| system | P1 | LR | 221 | 82.82% [78.29%, 87.36%] | 97.26% [90.91%, 100.00%] | 8.25% [5.59%, 11.19%] |
| system | P1 | RF | 221 | 80.23% [75.52%, 85.09%] | 100.00% [100.00%, 100.00%] | 18.19% [13.77%, 23.28%] |

## Quyết định phát hành

Không ứng viên nào đạt đồng thời accuracy chọn lọc ≥ 70% và coverage ≥ 30% trên hai trục với gốc P1. Workbench dùng hướng điều tra chung.

## Ma trận nhầm lẫn

Hàng là nhãn thật. Guess là dự đoán bắt buộc. Predicted là dự đoán sau từ chối.

### fault_type / oracle / rule / guess

| Nhãn thật | cpu | memory | disk | delay | connection | application | unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| cpu | 249 | 633 | 0 | 0 | 0 | 0 | 0 |
| memory | 216 | 144 | 0 | 0 | 0 | 0 | 0 |
| disk | 243 | 639 | 0 | 114 | 0 | 0 | 0 |
| delay | 45 | 156 | 0 | 963 | 0 | 0 | 0 |
| connection | 72 | 222 | 0 | 636 | 0 | 0 | 0 |
| application | 342 | 0 | 0 | 42 | 9 | 0 | 0 |

### fault_type / oracle / rule / predicted

| Nhãn thật | cpu | memory | disk | delay | connection | application | unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| cpu | 42 | 0 | 0 | 0 | 0 | 0 | 840 |
| memory | 0 | 0 | 0 | 0 | 0 | 0 | 360 |
| disk | 66 | 0 | 0 | 12 | 0 | 0 | 918 |
| delay | 0 | 0 | 0 | 84 | 0 | 0 | 1080 |
| connection | 18 | 0 | 0 | 24 | 0 | 0 | 888 |
| application | 0 | 0 | 0 | 6 | 0 | 0 | 387 |

### fault_type / oracle / LR / guess

| Nhãn thật | cpu | memory | disk | delay | connection | application | unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| cpu | 762 | 0 | 36 | 0 | 84 | 0 | 0 |
| memory | 39 | 303 | 0 | 0 | 18 | 0 | 0 |
| disk | 30 | 15 | 816 | 6 | 129 | 0 | 0 |
| delay | 21 | 0 | 3 | 693 | 447 | 0 | 0 |
| connection | 6 | 12 | 39 | 216 | 657 | 0 | 0 |
| application | 0 | 0 | 0 | 3 | 3 | 387 | 0 |

### fault_type / oracle / LR / predicted

| Nhãn thật | cpu | memory | disk | delay | connection | application | unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| cpu | 45 | 0 | 0 | 0 | 0 | 0 | 837 |
| memory | 0 | 42 | 0 | 0 | 0 | 0 | 318 |
| disk | 0 | 0 | 189 | 0 | 0 | 0 | 807 |
| delay | 0 | 0 | 0 | 90 | 21 | 0 | 1053 |
| connection | 0 | 0 | 0 | 0 | 51 | 0 | 879 |
| application | 0 | 0 | 0 | 0 | 0 | 192 | 201 |

### fault_type / oracle / RF / guess

| Nhãn thật | cpu | memory | disk | delay | connection | application | unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| cpu | 767 | 0 | 5 | 0 | 110 | 0 | 0 |
| memory | 42 | 318 | 0 | 0 | 0 | 0 | 0 |
| disk | 16 | 11 | 837 | 7 | 124 | 1 | 0 |
| delay | 25 | 0 | 0 | 534 | 605 | 0 | 0 |
| connection | 3 | 0 | 41 | 196 | 690 | 0 | 0 |
| application | 0 | 0 | 0 | 4 | 16 | 373 | 0 |

### fault_type / oracle / RF / predicted

| Nhãn thật | cpu | memory | disk | delay | connection | application | unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| cpu | 120 | 0 | 0 | 0 | 6 | 0 | 756 |
| memory | 0 | 43 | 0 | 0 | 0 | 0 | 317 |
| disk | 0 | 0 | 253 | 4 | 3 | 0 | 736 |
| delay | 7 | 0 | 0 | 102 | 0 | 0 | 1055 |
| connection | 0 | 0 | 0 | 0 | 14 | 0 | 916 |
| application | 0 | 0 | 0 | 1 | 0 | 159 | 233 |

### fault_type / P1 / rule / guess

| Nhãn thật | cpu | memory | disk | delay | connection | application | unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| cpu | 249 | 633 | 0 | 0 | 0 | 0 | 0 |
| memory | 216 | 144 | 0 | 0 | 0 | 0 | 0 |
| disk | 234 | 644 | 0 | 118 | 0 | 0 | 0 |
| delay | 112 | 158 | 0 | 894 | 0 | 0 | 0 |
| connection | 104 | 241 | 0 | 580 | 2 | 0 | 3 |
| application | 342 | 1 | 0 | 50 | 0 | 0 | 0 |

### fault_type / P1 / rule / predicted

| Nhãn thật | cpu | memory | disk | delay | connection | application | unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| cpu | 28 | 0 | 0 | 0 | 0 | 0 | 854 |
| memory | 0 | 0 | 0 | 0 | 0 | 0 | 360 |
| disk | 28 | 0 | 0 | 12 | 0 | 0 | 956 |
| delay | 0 | 0 | 0 | 89 | 0 | 0 | 1075 |
| connection | 9 | 0 | 0 | 21 | 0 | 0 | 900 |
| application | 0 | 0 | 0 | 6 | 0 | 0 | 387 |

### fault_type / P1 / LR / guess

| Nhãn thật | cpu | memory | disk | delay | connection | application | unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| cpu | 767 | 0 | 18 | 0 | 97 | 0 | 0 |
| memory | 39 | 307 | 0 | 0 | 14 | 0 | 0 |
| disk | 32 | 14 | 786 | 45 | 119 | 0 | 0 |
| delay | 25 | 0 | 3 | 610 | 525 | 1 | 0 |
| connection | 16 | 4 | 43 | 186 | 681 | 0 | 0 |
| application | 0 | 0 | 0 | 10 | 20 | 363 | 0 |

### fault_type / P1 / LR / predicted

| Nhãn thật | cpu | memory | disk | delay | connection | application | unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| cpu | 42 | 0 | 0 | 0 | 0 | 0 | 840 |
| memory | 0 | 40 | 0 | 0 | 0 | 0 | 320 |
| disk | 0 | 0 | 173 | 0 | 0 | 0 | 823 |
| delay | 0 | 0 | 0 | 79 | 8 | 0 | 1077 |
| connection | 0 | 0 | 0 | 0 | 32 | 0 | 898 |
| application | 0 | 0 | 0 | 0 | 0 | 180 | 213 |

### fault_type / P1 / RF / guess

| Nhãn thật | cpu | memory | disk | delay | connection | application | unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| cpu | 778 | 0 | 4 | 0 | 100 | 0 | 0 |
| memory | 38 | 322 | 0 | 0 | 0 | 0 | 0 |
| disk | 12 | 16 | 847 | 16 | 103 | 2 | 0 |
| delay | 25 | 0 | 0 | 451 | 688 | 0 | 0 |
| connection | 3 | 0 | 31 | 170 | 726 | 0 | 0 |
| application | 0 | 0 | 0 | 11 | 29 | 353 | 0 |

### fault_type / P1 / RF / predicted

| Nhãn thật | cpu | memory | disk | delay | connection | application | unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| cpu | 102 | 0 | 0 | 0 | 7 | 0 | 773 |
| memory | 0 | 54 | 0 | 0 | 0 | 0 | 306 |
| disk | 0 | 0 | 238 | 3 | 3 | 0 | 752 |
| delay | 4 | 0 | 0 | 115 | 7 | 0 | 1038 |
| connection | 0 | 0 | 0 | 0 | 20 | 0 | 910 |
| application | 0 | 0 | 0 | 3 | 0 | 151 | 239 |

### system / oracle / rule / guess

| Nhãn thật | cpu | memory | disk | delay | connection | application | unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| cpu | 33 | 81 | 0 | 0 | 0 | 0 | 0 |
| memory | 12 | 156 | 0 | 0 | 0 | 0 | 0 |
| disk | 15 | 99 | 0 | 24 | 0 | 0 | 0 |
| delay | 6 | 15 | 0 | 153 | 0 | 0 | 0 |
| connection | 6 | 99 | 0 | 81 | 0 | 0 | 0 |
| application | 90 | 6 | 0 | 6 | 3 | 0 | 0 |

### system / oracle / rule / predicted

| Nhãn thật | cpu | memory | disk | delay | connection | application | unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| cpu | 0 | 0 | 0 | 0 | 0 | 0 | 114 |
| memory | 0 | 0 | 0 | 0 | 0 | 0 | 168 |
| disk | 0 | 0 | 0 | 0 | 0 | 0 | 138 |
| delay | 0 | 0 | 0 | 0 | 0 | 0 | 174 |
| connection | 0 | 0 | 0 | 0 | 0 | 0 | 186 |
| application | 0 | 0 | 0 | 0 | 0 | 0 | 105 |

### system / oracle / LR / guess

| Nhãn thật | cpu | memory | disk | delay | connection | application | unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| cpu | 102 | 0 | 3 | 0 | 9 | 0 | 0 |
| memory | 3 | 165 | 0 | 0 | 0 | 0 | 0 |
| disk | 3 | 9 | 105 | 0 | 21 | 0 | 0 |
| delay | 0 | 0 | 0 | 138 | 36 | 0 | 0 |
| connection | 9 | 0 | 12 | 12 | 153 | 0 | 0 |
| application | 0 | 0 | 0 | 12 | 0 | 93 | 0 |

### system / oracle / LR / predicted

| Nhãn thật | cpu | memory | disk | delay | connection | application | unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| cpu | 0 | 0 | 0 | 0 | 0 | 0 | 114 |
| memory | 0 | 18 | 0 | 0 | 0 | 0 | 150 |
| disk | 0 | 0 | 15 | 0 | 0 | 0 | 123 |
| delay | 0 | 0 | 0 | 0 | 0 | 0 | 174 |
| connection | 0 | 0 | 0 | 0 | 0 | 0 | 186 |
| application | 0 | 0 | 0 | 0 | 0 | 12 | 93 |

### system / oracle / RF / guess

| Nhãn thật | cpu | memory | disk | delay | connection | application | unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| cpu | 113 | 0 | 1 | 0 | 0 | 0 | 0 |
| memory | 0 | 168 | 0 | 0 | 0 | 0 | 0 |
| disk | 2 | 4 | 105 | 0 | 25 | 2 | 0 |
| delay | 0 | 0 | 0 | 83 | 91 | 0 | 0 |
| connection | 2 | 0 | 5 | 9 | 170 | 0 | 0 |
| application | 0 | 0 | 0 | 12 | 0 | 93 | 0 |

### system / oracle / RF / predicted

| Nhãn thật | cpu | memory | disk | delay | connection | application | unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| cpu | 0 | 0 | 0 | 0 | 0 | 0 | 114 |
| memory | 0 | 42 | 0 | 0 | 0 | 0 | 126 |
| disk | 0 | 0 | 32 | 0 | 0 | 0 | 106 |
| delay | 0 | 0 | 0 | 0 | 0 | 0 | 174 |
| connection | 0 | 0 | 0 | 0 | 0 | 0 | 186 |
| application | 0 | 0 | 0 | 0 | 0 | 53 | 52 |

### system / P1 / rule / guess

| Nhãn thật | cpu | memory | disk | delay | connection | application | unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| cpu | 33 | 81 | 0 | 0 | 0 | 0 | 0 |
| memory | 12 | 156 | 0 | 0 | 0 | 0 | 0 |
| disk | 15 | 99 | 0 | 24 | 0 | 0 | 0 |
| delay | 17 | 21 | 0 | 136 | 0 | 0 | 0 |
| connection | 9 | 99 | 0 | 78 | 0 | 0 | 0 |
| application | 101 | 0 | 0 | 4 | 0 | 0 | 0 |

### system / P1 / rule / predicted

| Nhãn thật | cpu | memory | disk | delay | connection | application | unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| cpu | 0 | 0 | 0 | 0 | 0 | 0 | 114 |
| memory | 0 | 0 | 0 | 0 | 0 | 0 | 168 |
| disk | 0 | 0 | 0 | 0 | 0 | 0 | 138 |
| delay | 0 | 0 | 0 | 3 | 0 | 0 | 171 |
| connection | 0 | 0 | 0 | 4 | 0 | 0 | 182 |
| application | 1 | 0 | 0 | 0 | 0 | 0 | 104 |

### system / P1 / LR / guess

| Nhãn thật | cpu | memory | disk | delay | connection | application | unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| cpu | 104 | 0 | 3 | 0 | 7 | 0 | 0 |
| memory | 3 | 165 | 0 | 0 | 0 | 0 | 0 |
| disk | 6 | 7 | 105 | 0 | 20 | 0 | 0 |
| delay | 0 | 0 | 16 | 126 | 32 | 0 | 0 |
| connection | 7 | 0 | 12 | 30 | 137 | 0 | 0 |
| application | 0 | 0 | 0 | 9 | 0 | 96 | 0 |

### system / P1 / LR / predicted

| Nhãn thật | cpu | memory | disk | delay | connection | application | unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| cpu | 0 | 0 | 0 | 0 | 0 | 0 | 114 |
| memory | 0 | 20 | 0 | 0 | 0 | 0 | 148 |
| disk | 0 | 0 | 16 | 0 | 0 | 0 | 122 |
| delay | 0 | 0 | 0 | 4 | 2 | 0 | 168 |
| connection | 0 | 0 | 0 | 0 | 0 | 0 | 186 |
| application | 0 | 0 | 0 | 0 | 0 | 31 | 74 |

### system / P1 / RF / guess

| Nhãn thật | cpu | memory | disk | delay | connection | application | unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| cpu | 113 | 0 | 1 | 0 | 0 | 0 | 0 |
| memory | 0 | 168 | 0 | 0 | 0 | 0 | 0 |
| disk | 4 | 3 | 105 | 0 | 24 | 2 | 0 |
| delay | 0 | 0 | 7 | 85 | 82 | 0 | 0 |
| connection | 0 | 0 | 6 | 31 | 149 | 0 | 0 |
| application | 0 | 0 | 0 | 2 | 13 | 90 | 0 |

### system / P1 / RF / predicted

| Nhãn thật | cpu | memory | disk | delay | connection | application | unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| cpu | 0 | 0 | 0 | 0 | 0 | 0 | 114 |
| memory | 0 | 61 | 0 | 0 | 0 | 0 | 107 |
| disk | 0 | 0 | 43 | 0 | 0 | 0 | 95 |
| delay | 0 | 0 | 0 | 0 | 0 | 0 | 174 |
| connection | 0 | 0 | 0 | 0 | 1 | 0 | 185 |
| application | 0 | 0 | 0 | 0 | 0 | 56 | 49 |


## Ứng dụng và đề án v3

- T4 định dạng độ tin cậy T2 riêng, hiển thị tên dịch vụ từ alias kho dữ liệu khi có, nêu tên metric, robust z và onset. Ca RE2 minh họa chưa có log lỗi theo severity đủ để hiển thị.
- Nhánh T2 trả lời dùng playbook chung có nhãn rủi ro. Nhánh T2 từ chối giữ hướng điều tra riêng. TP gộp theo dịch vụ và ưu tiên tối đa năm mục ban đầu.
- [Ảnh trả lời](../../docs/screenshots/wb_recommend.png) và [ảnh từ chối](../../docs/screenshots/wb_recommend_abstain.png). Ảnh từ chối phát lại quyết định có thật từ fold CPU seed 1307, confidence 0.154284 dưới ngưỡng 0.178559. Các fixture được giữ nguyên đặc trưng suy luận.
- Đề án v3 vẽ lại Hình 3.2, thay Hình 4.12, cập nhật mục 4.9.6, đánh dấu D3 và tỷ lệ Qwen còn chờ. Giữ bản v2. Chưa kiểm tra trong Word desktop.
- Huấn luyện và dựng đặc trưng LR/RF: 227,41 giây CPU. Không đánh giá LightGBM vì hai ứng viên được đăng ký là LR và RF.

Kiểm thử tập trung theo danh sách tệp mã nguồn: 89 test đạt. PDF đề án v3 có 80 trang, một bìa và 30 phương trình OMML trong bản Word.
