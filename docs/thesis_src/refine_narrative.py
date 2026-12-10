"""Tighten the final prose and remove unsupported repeated comparisons."""
from revise_prompt_f import read, write, replace
import re


def main():
    n='00_front.txt';s=read(n)
    s=replace(s,'Trong các hệ thống dựa trên dịch vụ','**Từ khóa:**','''Trong hệ thống microservice, dịch vụ báo lỗi có thể chỉ là nơi triệu chứng xuất hiện. LogRCA gom metric, log và quan hệ gọi vào đồ thị theo thời điểm cắt, rồi xếp hạng nguyên nhân. Khi dữ liệu thiếu hoặc điểm tin cậy thấp, công cụ ghi lý do từ chối để người vận hành biết cần kiểm tra gì thêm.

Đề án đo độ sâu cần thiết, sửa bước đi ngẫu nhiên hay dừng ở nút cụt và đưa đặc trưng vị trí vào hai kiến trúc đối chiếu. Sau đó, đề án kết hợp điểm ngoài fold và kiểm tra đóng góp của các nguồn bằng đối chứng bỏ hoặc xáo cạnh.

Trên 735 ca development RCAEval, P1 đạt Hit@1 0,8607 khi giữ riêng loại lỗi và 0,8814 khi giữ riêng hệ thống. Cả hai khoảng tin cậy ghép cặp của chênh lệch so với RF đầy đủ nằm trên 0. Loại toàn bộ đặc trưng walk làm GATv2 FULL giảm điểm, còn đối chứng fusion chưa chứng minh riêng giá trị của truyền tin. Sản phẩm dùng P1 cho phát hiện lỗi và tìm gốc, max_z sớm cho ảnh hưởng và resolver luật cho vai trò. Đây là kiểm định chéo trên development.''')
    a=s.index('In service-based');b=s.index('**Keywords:**',a)
    s=s[:a]+'''In microservice systems, the service that raises an alert may only expose a symptom. LogRCA assembles cutoff-scoped telemetry and call relationships, ranks candidate causes, and reports an explicit abstention when evidence or confidence is insufficient.

The project measured the depth needed by the data, revised walks that terminated at sinks, and compared two base architectures with the same positional features. It combined out-of-fold scores and checked edge-removal and edge-shuffle controls.

On 735 RCAEval development cases, P1 achieved Hit@1 of 0.8607 and 0.8814 under fault-type and system cross-validation, respectively. Paired confidence intervals for the gain over the full Random Forest baseline lie above zero. Removing all walk features reduced FULL GATv2 scores. Fusion controls leave the independent contribution of message passing unresolved. The application retains P1 for detection and root ranking, early max_z for impact and a rule resolver for service roles. Results are limited to development cross-validation.

'''+s[b:]
    write(n,s)

    n='05_ch4.txt';s=read(n)
    s=replace(s,'Bảng 4.13 trình bày trọng số trung bình','### 4.6.2.', '''Các đường phân phối cho thấy cổng dùng GATv2 nhiều hay ít tùy nhiệm vụ và hệ thống. Đây là trọng số học được trên development. Chúng không phải là xác suất mô hình đúng hay phép đo đóng góp nhân quả của cạnh.''')
    s=re.sub(r'^(@T Bảng 4\.)(1[4-9])(?=\.)',lambda m:m[1]+str(int(m[2])-1),s,flags=re.M)
    s=re.sub(r'(?<!@T )\bBảng 4\.(1[4-9])(?!\d)',lambda m:'Bảng 4.'+str(int(m[1])-1),s)
    s=s.replace('81 bài kiểm thử tự động','84 bài kiểm thử tự động trong lần chốt Prompt E')
    s=s.replace('ứng dụng xử lý một sự cố','ứng dụng xử lý một snapshot đã chuẩn bị')
    s=re.sub(r'^@PENDING .*$', '@PENDING Cần bổ sung ảnh chụp Workbench của ca Sock Shop chạy P1 và ca Train Ticket chạy Dense có cặp bị từ chối. Các ảnh dưới đây minh họa phiên bản Workbench lịch sử.',s,flags=re.M)
    s=s.replace('Đây là **kết quả dương đầu tiên** của đề án vượt được mốc không dùng truyền tin.','Mức hơn RF đầy đủ ổn định theo phép lấy mẫu lại các fold của development.')
    s=s.replace('Đây là cải thiện lớn nhất của đề án ở tầng mô hình gốc.','Hai cấu hình khác nhau ở cả kiến trúc và đặc trưng đầu vào.')
    s=s.replace('P3-Dense tương đương P1 ở GNN1','P3-Dense gần P1 ở GNN1').replace('P3-Dense và kết hợp có cổng (G1–G3) tương đương P1 nhưng không vượt','P3-Dense và các cổng chưa đáp ứng điều kiện thay P1')
    write(n,s)

    n='06_ketluan.txt';s=read(n)
    s=replace(s,'Đề án đã xây dựng','## 2. Đóng góp','''LogRCA đưa dữ liệu cutoff, đồ thị phụ thuộc và mức tin cậy vào cùng một luồng chẩn đoán. Tại mỗi lượt, xếp hạng gốc thu hẹp danh sách dịch vụ cần xem. Kết quả ảnh hưởng cho biết cặp dịch vụ–horizon nào có tín hiệu, còn trạng thái từ chối báo khi hệ thống không đủ chắc chắn để trả lời.

P1 đạt Hit@1 0,8607 và 0,8814 trên hai trục RCAEval, cao hơn RF đầy đủ trong các khoảng bootstrap ghép cặp theo fold. Các thí nghiệm loại bỏ cho thấy đặc trưng walk giúp GATv2 FULL, trong khi đối chứng fusion chưa chứng minh được lợi ích riêng của truyền tin. Dense có giá trị làm đối chứng. Không biến thể kết hợp có cổng nào đạt điều kiện thay P1.

Bản sản phẩm giữ P1 cho phát hiện lỗi và tìm gốc, max_z sớm cho ảnh hưởng và resolver cho vai trò. Prompt E thử tăng độ phủ của hai công cụ cuối, nhưng các ứng viên chưa qua ngưỡng đã đăng ký. Kết quả kiểm định chéo cho biết sản phẩm hữu ích đến đâu trên development. Hội đồng cần đọc độ đúng cùng với độ phủ và điều kiện của phép chấm.''')
    s=s.replace('So sánh có kiểm soát các cách kết hợp logit** (P0, P1, P2, P3-Dense, P3-GATv2 và kết hợp có cổng G1–G3)','So sánh có kiểm soát các cách kết hợp logit** (P0, P1, P3-Dense, P3-GATv2 và các cổng; P2 dừng ở điều kiện dữ liệu)')
    write(n,s)


if __name__=='__main__': main()
