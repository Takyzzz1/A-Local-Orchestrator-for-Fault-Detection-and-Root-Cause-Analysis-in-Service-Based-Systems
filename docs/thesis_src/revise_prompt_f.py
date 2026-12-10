"""Apply the reviewed revisions to the imported thesis markup, once."""
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parent

def read(n): return (ROOT/n).read_text(encoding='utf-8')
def write(n,s): (ROOT/n).write_text(s,encoding='utf-8')
def figure(file, title, intro, width=15.8):
    return f'\n\n{intro} Hình {{FIG}} minh họa bước này.\n\n@IMG {file} | {width} | Hình {{FIG}}. {title}\n\n'
def replace(s,start,end,new):
    a=s.index(start);b=s.index(end,a+len(start));return s[:a]+new+'\n\n'+s[b:]

EXPLAIN={
 '1.1':('h_j và h_i là biểu diễn nút gửi và nút nhận. W_L, W_R chiếu hai vai trò, a đọc điểm e_ji. LeakyReLU là hàm chỉnh lưu có độ dốc nhỏ ở miền âm.','Đổi nút nhận có thể đổi thứ tự láng giềng được ưu tiên.'),
 '1.2':('N_in(i) là tập nút gửi tới i, u chạy qua tập này và α_ji là tỷ trọng của j.','Softmax biến điểm tương thích thành tỷ trọng cộng lại bằng một. Ví dụ cart nhận hai điểm ln(3) từ Redis và 0 từ frontend. Lấy mũ được 3 và 1, nên Redis nhận 0,75 và frontend nhận 0,25.'),
 '1.3':('o_i là đầu ra tổng hợp và b là độ lệch đầu ra. W_L h_j là giá trị gửi từ j.','Một đầu chú ý cộng các tín hiệu đến. Với giá trị 2 từ Redis, 0 từ frontend và b bằng 0, cart nhận 0,75 × 2 + 0,25 × 0 = 1,5. Đường tắt của nút nhận được cộng bên ngoài phép tích chập.'),
 '1.4':('L là số lớp, h_i^(l) là trạng thái tại lớp l, dấu ghép nối nối các vector. W_JK và b_JK là phép chiếu đầu ra.','Bộ mã hóa học cách giữ thông tin hữu ích từ các lớp nông và sâu cùng lúc.'),
 '1.5':('t là nút trước, v là nút hiện tại, x là bước kế tiếp. d đo khoảng cách, p và q điều chỉnh thiên hướng quay lại hoặc đi xa.','Đây là trọng số lý thuyết của node2vec để đối chiếu với walk hiện hành.'),
 '1.6':('p là phân phối dừng dạng cột, P là ma trận chuyển theo hàng, e là phân phối khởi đầu và α là xác suất tiếp tục.','Mỗi bước pha trộn lượng xác suất đi theo cạnh với lượng trở về điểm khởi đầu. Công thức này trình bày trường hợp ma trận chuyển có tổng hàng bằng một.'),
 '1.7':('A là ma trận kề, D là đường chéo tổng trọng số cạnh ra, P là ma trận chuyển, i là nút và K là số bước tối đa.','Đường chéo của lũy thừa ma trận ghi khả năng quay lại nút xuất phát.'),
 '1.8':('L_j là mất mát nhiệm vụ j, σ_j là tham số độ bất định và L là mất mát tổng.','Dạng lý thuyết này minh họa cách cân bằng nhiệm vụ. P2 chưa có lượt chạy hợp lệ trong đề án.'),
 '1.9':('N là số ca, r_i là hạng của gốc thật ở ca i, k là số ứng viên đầu và 1(·) là hàm chỉ báo.','Hit@k đếm số lần tìm trúng trong nhóm đầu. MRR thưởng vị trí càng gần đầu danh sách.'),
 '1.10':('C là số lớp. TP, FP, FN là đúng dương, dương giả và âm giả. R_j và P_j là recall và precision ở điểm j trên đường cong.','Macro-F1 cho các lớp trọng số như nhau. AP tóm tắt chất lượng đưa dịch vụ dương lên trước qua các ngưỡng.'),
 '3.1':('V là tập nút, E là tập cạnh sử dụng, E_obs là cạnh quan sát, t(e) là thời điểm sự kiện và t_c là cutoff cấu trúc.','Cạnh tài liệu được ghi nguồn riêng. Tín hiệu quan sát phát sinh sau cutoff không được thêm vào cấu trúc.'),
 '3.2':('v là dịch vụ, t là khung. x̃ là vector giá trị, m là mặt nạ quan sát và dấu ghép nối giữ hai vector cạnh nhau.','Mặt nạ cho mạng biết giá trị nào thực sự được quan sát.'),
 'telemetry':('x là trung vị khung, μ là trung vị neo, MAD là độ lệch tuyệt đối trung vị ở neo, d là thang đo và z_tel là độ lệch đã cắt trần của tensor.','Độ lệch đo riêng theo kênh làm tín hiệu giữa các dịch vụ dễ so sánh hơn. Nhánh max_z riêng dùng độ lệch chưa cắt.'),
 '3.3':('i là nút, k là số bước, P_call chỉ dùng chiều gọi, P_sym thêm chiều ngược với cùng trọng số.','Hai dãy quay về giúp phân biệt nút nằm trên chu trình và nút ở cuối nhánh.'),
 '3.4':('c là ứng viên, e_c đặt toàn bộ khối lượng tại c, p_c là phân phối dừng, P_β chuẩn hóa theo hàng, d đánh dấu nút cụt. β = 0,2 là trọng số chiều ngược so với 1 ở chiều gọi.','α = 0,15 là xác suất đi tiếp trong cấu hình tìm gốc được chọn. Khi bắt đầu tại Redis, cạnh ngược Redis → cart là lối duy nhất. Một bước để lại 0,85 tại Redis và đưa 0,15 tới cart. Từ cart, trọng số ra là 1 tới Redis và 0,2 tới frontend, nên lượt tiếp theo để khoảng 0,869 tại Redis, 0,128 tại cart và 0,004 tại frontend sau làm tròn. Đây là xác suất ghé qua của walk.'),
 '3.5':('r_ji là vector one-hot của loại cạnh và W_E chiếu nó vào phép tính điểm. Các ký hiệu còn lại dùng như ở Chương 1.','Chiều gọi và chiều bị gọi có thể nhận trọng số khác nhau dù dùng chung ma trận chiếu nút.'),
 'u_res':('l là chỉ số lớp, E và R là cạnh và thuộc tính loại cạnh. ELU tác động lên phần thông điệp và LayerNorm chuẩn hóa tổng.','Đường tắt giữ trạng thái trước khi cộng thông điệp mới. Chuẩn hóa diễn ra sau phép cộng.'),
 '3.6':('v_* là nút ảo, u_* là token học được, E⁺ là đồ thị đã thêm cạnh và i là nút thật.','Nút ảo nhận và gửi thông tin bằng các lớp chú ý cùng mô hình. Gửi từ một dịch vụ qua nút ảo tới dịch vụ khác cần hai lần truyền.'),
 '3.7':('i là ca, C_i là tập ứng viên, c* là gốc thật, a chạy qua các ứng viên và s là logit.','Mất mát thưởng việc đưa gốc thật lên trên các ứng viên cùng ca.'),
 'p1_norm':('m là nguồn, x là đối tượng, z_m là logit thô, μ_m và σ_m là trung bình và độ lệch chuẩn tổng thể trong phạm vi chuẩn hóa, d_m là mẫu số an toàn.','GNN1 lấy thống kê của cửa sổ trên fit rồi áp cho val. GNN2 chuẩn hóa giữa các ứng viên mỗi ca. GNN-P chuẩn hóa giữa các nút trong từng horizon của mỗi ca.'),
 '3.8':('M là tập nguồn, w_m là trọng số không âm và s là điểm kết hợp.','Ví dụ trong hình, xét theo thứ tự Redis, cart, frontend, checkout. Ba kênh GATv2, MLP, RF tại Redis có điểm chuẩn hóa 1, 1, 1. Với trọng số 0,5, 0,25, 0,4, Redis được 1,15. Cộng tương tự cho ba nút còn lại cho −0,15, −0,65 và −0,35. Hệ số minh họa không bị ép có tổng bằng một.'),
 '3.9':('u là vector logit đã ghép rồi chuẩn hóa và chặn theo thống kê fit. W_1, W_2 và b_1, b_2 là trọng số và độ lệch của hai phép chiếu. z_Dense là logit cuối.','Trong ví dụ một chiều ẩn, lấy hai đầu vào chuẩn hóa của Redis là (1, 1). Hàng trọng số (1, −0,5) cho 0,5. ELU giữ 0,5; khi suy luận, dropout tắt. Nếu hệ số ra bằng 2 và độ lệch bằng 0 thì logit là 1.'),
 'gate1':('G chỉ GATv2, R chỉ RF, i là đối tượng, b là tham số cổng dùng chung và s_i là điểm kết hợp.','Cổng dùng một tỷ lệ cố định cho mọi đối tượng trong cùng nhiệm vụ và lượt fit.'),
 'u_gate':('m_i là vector mô tả đối tượng, v và b là tham số tuyến tính và g_i là hệ số GATv2.','Cổng có thể đổi tỷ trọng giữa hai nguồn khi độ bất thường hoặc vị trí thay đổi.'),
 'gate3':('W và b tạo điểm chọn nguồn, π_i,m là tỷ trọng của nguồn m và s_i là tổng điểm.','Softmax cho từng nguồn một phần của tổng tỷ trọng bằng một. max_z chỉ là nguồn bổ sung cho GNN-P.'),
 '3.10':('Δ là mức hơn mốc, d_0 và d_s là mức giảm do bỏ và xáo cạnh, Δ_weak là chênh lệch ở fold yếu nhất và CI_min là cận dưới.','Cổng cần đồng thời bằng chứng có cải thiện, có đóng góp của cạnh theo đối chứng và giữ kết quả ở nhóm yếu nhất.'),
 'temperature':('z là vector điểm, p_j là xác suất cho lớp hoặc ứng viên j, T là nhiệt độ dương, NLL_OOF là mất mát log âm trên dự đoán ngoài fold của phần fit.','Ví dụ thu gọn về Redis và cart, chênh logit là 2 thì T = 1 cho xác suất Redis khoảng 0,881. T = 2 cho khoảng 0,731. Redis vẫn đứng trước cart. Với đầu ra nhị phân, mã dùng sigmoid(z/T).'),
 'ece':('B_b là bin độ tin cậy thứ b, N là số quyết định, acc là tỷ lệ đúng, conf là độ tin cậy trung bình.','ECE cộng độ lệch giữa lời dự báo độ tin cậy và tỷ lệ đúng quan sát được, có trọng số theo số mẫu mỗi bin.'),
 '3.11':('γ là ngưỡng, Acc_fit là tỷ lệ đúng trong phần trả lời và Cov_fit là tỷ lệ được trả lời trên OOF của fit.','Ví dụ độ tin cậy đã sắp xếp là 0,90, 0,80, 0,73 và 0,60, với ba quyết định đầu đúng. Ngưỡng 0,60 giữ cả bốn quyết định và đạt 75%, nên phủ rộng hơn các ngưỡng cao. Nếu quyết định ở 0,73 cũng sai, ngưỡng được chọn là 0,80, giữ hai quyết định đúng. Các mẫu bằng đúng ngưỡng được giữ cùng nhau.'),
}


def main():
    n='02_ch1.txt';s=read(n)
    s=s.replace('@EQ 1.3','@EQ 1.3'+figure('attention.png','Redis và frontend gửi tín hiệu tới cart theo trọng số chú ý','Dùng cùng ca minh họa Redis xuyên suốt các chương.')+figure('gat_dynamic.png','Thứ tự ưu tiên láng giềng quan sát tại hai nút nhận','Attention tĩnh và động khác nhau ở khả năng đổi thứ tự ưu tiên.'))
    s=s.replace('Trong đề án, GATv2 là kiến trúc chính cho mọi công cụ học.', 'GATv2 FULL dùng một đầu chú ý, tắt self-loop và để residual bên ngoài lớp tích chập. Hai phép chiếu gửi và nhận tách riêng. Với nhiều đầu, PyG ghép theo cấu hình mặc định, nhưng thiết lập này chỉ dùng một đầu.')
    s=s.replace('trong đó AGG là phép ghép (concat), lấy cực đại (max) hoặc attention.','')
    s=s.replace('giúp truyền thông tin toàn đồ thị chỉ trong một bước','tạo đường tắt thông tin qua một nút chung').replace('nên thông tin đi khắp đồ thị chỉ trong một bước','nên hai nút bất kỳ có thể trao đổi qua nút chung sau hai lớp')
    s=s.replace('Khi walk vừa đi từ nút t sang nút v, xác suất chưa chuẩn hóa đi tiếp sang nút x là:', 'Khi walk vừa đi từ nút t sang nút v, trọng số chưa chuẩn hóa của bước tiếp theo tới x được xác định dưới đây. Công thức chỉ dùng để so sánh.')
    s=s.replace('Trong đó r_i là thứ hạng của gốc thật trong sự cố i.','')
    write(n,s)

    n='03_ch2.txt';s=read(n)
    s=replace(s,'## 2.4.','## 2.5.', '''## 2.4. Những thử nghiệm đã định hình giải pháp

Mạng cũ chưa tận dụng tốt tín hiệu gần gốc. Đề án đo khoảng cách gốc–dịch vụ bị ảnh hưởng trước khi tăng số lớp. Phân vị dùng thiết kế cho K∗ = 2 bước, trong khi walk cũ thường dừng chưa tới một bước. Nhóm làm lại walk hai chiều và khởi động lại, sau đó đưa PPR theo ứng viên và RWPE vào đặc trưng.

Tiếp theo, đề án đặt GATv2 FULL cạnh MLP dùng cùng bộ đặc trưng để hỏi phần truyền tin còn giúp được bao nhiêu. Kết quả của GATv2 FULL trên tìm gốc tốt hơn GATv2 cũ, song các thử nghiệm bỏ cạnh và xáo cạnh khiến kết luận về truyền tin phải thận trọng. Các kết quả này được trình bày ở Chương 4.

Theo định hướng của người hướng dẫn, đề án tách huấn luyện độc lập, cộng logit, huấn luyện chung và kết hợp muộn. Huấn luyện chung dừng ở kiểm tra điều kiện đầu vào vì các nhiệm vụ có đơn vị và thời điểm dự đoán khác nhau. Kết hợp có cổng cũng được thử và giữ ở vai trò đối chứng. Cuối cùng, đề án hiệu chỉnh mức tin cậy để ứng dụng có thể từ chối ca khó.

Kiểm toán định danh cho thấy danh mục đánh giá riêng ban đầu trùng 735/735 ca với tập refit. Nhóm bỏ bước mở danh mục và diễn giải toàn bộ RCAEval theo kiểm định chéo trên development. Tham chiếu Corpus B thuộc lịch sử sandbox và không chứng minh khả năng khái quát độc lập trên RCAEval.''')
    write(n,s)

    n='04_ch3.txt';s=read(n)
    s=s.replace('## 3.1. Tổng quan giải pháp','## 3.1. Tổng quan giải pháp\n\nSau khi đo độ sâu và phát hiện walk cũ dừng sớm, đề án sửa cách đi qua đồ thị rồi đưa đặc trưng đó vào hai kiến trúc đối chiếu. P1 được chọn cho phát hiện lỗi và xếp hạng gốc sau khi thử Dense và kết hợp có cổng. Tầng tin cậy được đặt sau dự đoán để người vận hành biết lúc nào nên kiểm tra thêm.')
    s=s.replace('@EQ 3.1\n','@EQ 3.1'+figure('dkg_cutoff.png','Từ telemetry tới đồ thị trước khi chèn lỗi','Log và metric cho thấy triệu chứng. Trace hoặc tài liệu cung cấp quan hệ gọi.'))
    s=s.replace('Nội dung cụ thể tùy nguồn dữ liệu: với RCAEval, nút là các dịch vụ ứng dụng và cạnh là quan hệ gọi lấy từ tài liệu kiến trúc;', 'Nội dung tùy nguồn dữ liệu. Với RCAEval, nút là dịch vụ ứng dụng. Cạnh có nguồn observed hoặc documented;')
    s=s.replace('@EQ 3.2','@EQ 3.2\n\nCùng một thay đổi độ trễ có thể đáng kể ở dịch vụ ổn định và bình thường ở dịch vụ dao động mạnh. Đề án so từng khung với cửa sổ neo để đưa mức lệch về cùng thang.\n\n@EQ telemetry')
    s=s.replace('trên cả đồ thị có hướng (có cạnh ngược) và đồ thị vô hướng:', 'trên đồ thị theo chiều gọi và đồ thị đối xứng:')
    s=s.replace('@EQ 3.3','@EQ 3.3'+figure('rwpe.png','Dãy xác suất quay về theo số bước','Dãy quay về của frontend, cart và Redis cho thấy ảnh hưởng của vị trí và hướng cạnh.'))
    s=s.replace('@EQ 3.4','@EQ 3.4'+figure('ppr.png','PPR khởi đầu từ Redis và đi theo hai chiều','Màu trên mỗi nút biểu diễn khối lượng dừng từ ứng viên Redis.'))
    s=s.replace('Điểm p_c(v) cho biết nếu lỗi bắt đầu ở c thì khả năng "lan" tới v là bao nhiêu.', 'Điểm p_c(v) đo mức liên hệ theo đồ thị của v với c. Điểm này chưa xác nhận lan truyền sự cố.')
    s=s.replace('Thay vì coi mọi cạnh giống nhau, encoder phân biệt các loại quan hệ: gọi, bị gọi, cùng máy chủ (nếu có dữ liệu), sở hữu, tham chiếu. Mỗi loại cạnh r có ma trận chiếu riêng W_L^r (hoặc một vector one-hot mô tả loại cạnh đưa vào attention):','Encoder FULL dùng bốn loại cạnh: gọi, bị gọi, đi vào nút ảo và đi ra từ nút ảo. Mỗi cạnh có one-hot r và đi qua phép chiếu chung W_E. Hai ma trận chiếu nút giữ nguyên qua mọi loại cạnh.')
    s=s.replace('@EQ 3.6','@EQ 3.6'+figure('full.png','Khối GATv2 FULL, nút ảo và đầu ra ghép nhiều lớp','Hình theo dõi cart qua phép cộng residual, chuẩn hóa và ghép trạng thái giữa các lớp.'))
    s=s.replace('Cross-entropy có label smoothing','Cross-entropy').replace('Mỗi thành phần, mỗi cửa sổ','Mỗi đồ thị cửa sổ').replace('Binary cross-entropy; ngưỡng theo FAR mục tiêu','Binary cross-entropy').replace('Mỗi nút không phải gốc, mỗi tầm thời gian','Cặp dịch vụ–horizon có nhãn đủ điều kiện')
    s=s.replace('### 3.5.2.',figure('mlp.png','MLP xử lý vector của cart qua các lớp ẩn','Trong hình, cart giữ nguyên vector của mình ở bước suy luận. RWPE và PPR đã được tính từ đồ thị trước đó.')+'### 3.5.2.',1)
    s=s.replace('@EQ 3.8','@EQ p1_norm\n\n@EQ 3.8')
    s=replace(s,'Trước khi cộng, điểm của mỗi nguồn','### 3.6.3.', '''Bộ tối ưu L-BFGS-B học hệ số trên logit OOF của phần fit, dùng loss theo nhiệm vụ và phạt L2. GNN2 dùng loss theo danh sách ứng viên. GNN1 và GNN-P dùng mất mát nhị phân. Khi áp lên val, mô hình dùng đúng hợp đồng chuẩn hóa đã định. Tỷ trọng nguồn mô tả cách model dùng điểm, còn đối chứng mới kiểm tra giá trị riêng của truyền tin.

@NOTE Mỗi nguồn chấm trên một thang khác nhau. P1 quy về cùng thang, nhân hệ số và cộng. Có thể kiểm tra từng số hạng trong tổng, nên người vận hành thấy nguồn nào đẩy điểm của Redis lên.
'''+figure('p1_numbers.png','P1 tính tay trên bốn dịch vụ và ba nguồn tìm gốc','Cột max_z được giữ để đối chiếu với bài toán ảnh hưởng. P1 GNN2 chỉ cộng ba nguồn đầu.')+figure('candidate_flow.png','Từ đặc trưng của Redis đến quyết định trả lời','Đường dữ liệu tách điểm nguồn, điểm kết hợp và xác suất đã hiệu chỉnh.'))
    s=s.replace('một lớp ẩn, ReLU, dropout','một lớp ẩn 32 neuron, ELU, dropout 0,10 khi học')
    s=s.replace('Đề án thử hai biến thể đầu kết hợp:',figure('dense.png','P1 cộng tuyến tính, Dense học tương tác giữa điểm nguồn','Cùng điểm đầu vào ở Redis có thể tạo tương tác khác nhau qua lớp ẩn.')+'@NOTE Dense có thể học rằng hai nguồn đồng ý mạnh mới đáng tin. Đổi lại, cách giải thích theo từng trọng số nguồn kém trực tiếp hơn P1.\n\nĐề án thử hai biến thể đầu kết hợp:')
    s=replace(s,'Một cổng g_i học cho từng nút','### 3.6.6.', '''P1 dùng một bộ hệ số cho cả nhiệm vụ. Gated fusion thử cho bộ kết hợp xem thông tin của từng đối tượng trước khi quyết định mức tin vào các nguồn. Cả ba biến thể chỉ học từ điểm OOF đã lưu.

@EQ gate1
@EQ u_gate
@EQ gate3

Đặc trưng meta gồm bậc, quy mô cạnh, điểm PPR, chênh lệch điểm giữa các nguồn, độ tin cậy dẫn xuất và mặt nạ quan sát. G1 dùng hệ số chung, G2 cho hệ số biến thiên, còn G3 cho nhiều nguồn tham gia. Bước này chưa cho một biến thể đủ điều kiện thay P1.
'''+figure('gates.png','Ba cổng nhận cùng điểm nguồn nhưng phân bổ trọng số khác nhau','Hình đặt cạnh nhau trọng số cố định, cổng theo nút và hỗn hợp chuyên gia.'))
    s=s.replace('Xác suất của phương pháp đã chọn được hiệu chỉnh bằng temperature scaling trên dự đoán out-of-fold. Sau đó chọn ngưỡng tin cậy nhỏ nhất sao cho độ chính xác trên phần huấn luyện đạt ít nhất 70%:', 'Độ tin cậy thô của mạng chưa phản ánh đúng tần suất dự đoán trúng. Đề án fit nhiệt độ trên dự đoán OOF của phần fit rồi áp nguyên nhiệt độ lên val.\n\n@EQ temperature\n\n@EQ ece\n\nSau đó chọn ngưỡng giữ được nhiều quyết định nhất trong số các ngưỡng đạt accuracy fit tối thiểu 70%.')
    s=s.replace('trong đó c(x) là độ tin cậy đã hiệu chỉnh. Ca có độ tin cậy dưới ngưỡng được trả','Gọi c(x) là độ tin cậy sau hiệu chỉnh của quyết định x. Ca có độ tin cậy dưới ngưỡng, hoặc không tìm được ngưỡng đủ điều kiện, được trả')
    write(n,s)

    n='05_ch4.txt';s=read(n)
    s=s.replace('## 4.2. Giao thức thực nghiệm','## 4.2. Giao thức thực nghiệm'+figure('cv.png','Hai trục kiểm định chéo và lý do hủy danh mục đánh giá riêng','Mỗi lượt giữ riêng một hệ thống hoặc một loại lỗi. Hai trục có thể chứa cùng ca.'))
    s=s.replace('## 4.6. Kết quả',figure('ablation.png','Hit@1 giảm khi bỏ đặc trưng walk, JK, nút ảo và cạnh','So sánh dưới đây lấy FULL đã chọn độ sâu trên fit làm mốc.')+'## 4.6. Kết quả',1)
    s=s.replace('### 4.6.1.',figure('hit1.png','Hit@1 GNN2 theo hai trục và khoảng bootstrap theo fold','Các mốc GATv2 cũ, RF_full, FULL, P1 và Dense được đặt trên cùng thang.')+'### 4.6.1.',1)
    s=s.replace('## 4.8. Trả lời',figure('calibration.png','Reliability trước và sau temperature scaling, cùng đường risk–coverage','Ví dụ một lượt val GNN2 giữ riêng Sock Shop. Ngưỡng đánh dấu được chọn từ fit.')+figure('product.png','Độ chính xác trên phần được trả lời và coverage của các nhiệm vụ','Mỗi dấu biểu diễn một nhiệm vụ trên một trục development.')+'''### Tinh chỉnh sau khi đóng băng

Prompt E giữ cố định mô hình phát hiện lỗi và tìm gốc. Với GNN-P, mô hình dùng gốc P1 và hiệu chỉnh theo hệ thống trả lời được 70,05% / 71,68% số cặp trên hai trục, dưới mức yêu cầu 85%. Giới hạn nhiệt độ vẫn không giúp ca giữ riêng Sock Shop vượt ngưỡng. Đối chứng bỏ cạnh tăng cả độ đúng và độ phủ của cấu hình GATv2 được kiểm tra. Vì vậy, sản phẩm giữ max_z sớm.

Với GNN0, ghép resolver với GATv2 bổ sung chỉ nâng coverage từ 58,43% lên 59,18%, dưới yêu cầu tăng 10 điểm phần trăm. Resolver tiếp tục là phương pháp chính. Các kết quả này chưa làm phát sinh bản đóng băng mới.

## 4.8. Trả lời''',1)
    s=replace(s,'### 4.9.5.','## 4.10.', '''### 4.9.5. Hướng phát triển lớp giải thích

GNN3 và lớp điều phối bằng mô hình ngôn ngữ chưa phải thành phần đã được đánh giá trong sản phẩm RCAEval. Một lớp giải thích cục bộ chỉ phù hợp ở chế độ thăm dò, diễn giải các đầu ra có bằng chứng và không thay đổi quyết định của các mô hình đã khóa.''')
    s=s.replace('Danh mục được đặt tên "holdout" trong kho mã trùng 735/735 ca với dữ liệu huấn luyện, nên đề án không mở và không báo cáo kết quả trên danh mục này.','Danh mục outer từng được dự kiến để đánh giá riêng trùng 735/735 ca với tập refit. Đề án hủy bước đánh giá riêng.')
    s=s.replace('Holdout của Corpus B đã được mở một lần ở giai đoạn trước và chỉ là tham chiếu lịch sử (mục 2.4.5).','Corpus B chỉ là tham chiếu sandbox lịch sử.')
    write(n,s)

    for n in ('00_front.txt','01_modau.txt','03_ch2.txt','04_ch3.txt','05_ch4.txt','06_ketluan.txt'):
        s=read(n)
        s=s.replace('phần cải thiện đến chủ yếu từ đặc trưng random walk, còn đóng góp riêng của truyền tin chưa được chứng minh', 'đặc trưng random walk có giá trị trong thí nghiệm loại bỏ từng thành phần. Đối chứng fusion chưa chứng minh đóng góp riêng của truyền tin')
        s=s.replace('Edge-removal controls indicate that the gain comes mainly from random-walk features rather than from message passing itself.', 'Random-walk features contribute in the feature ablation. The fusion edge controls leave the independent contribution of message passing unresolved.')
        s=s.replace('riêng PPR đóng góp gần như toàn bộ phần này','bỏ riêng PPR cũng làm điểm giảm đáng kể. Các mức giảm của từng đối chứng không cộng dồn')
        s=s.replace('GNN3** (đề xuất hành động) và **LLM planner** chưa triển khai; LLM giải thích chưa chống được lệnh độc hại được chèn.','GNN3** (đề xuất hành động) và **LLM planner** là hướng phát triển.')
        s=s.replace('cháº¥m','chấm')
        write(n,s)

    n='00_abbr.txt';s=read(n)
    s+='''

# BẢNG KÝ HIỆU

| Ký hiệu | Ý nghĩa |
|---|---|
| h, o | Trạng thái nút và đầu ra tổng hợp |
| z, s | Logit nguồn và điểm sau kết hợp |
| c(x), γ, T | Độ tin cậy, ngưỡng trả lời, nhiệt độ |
| V, E, t_c | Tập nút, tập cạnh và thời điểm cắt |
| P, α, β | Ma trận chuyển, xác suất đi tiếp và trọng số chiều ngược trong PPR |
| e_ji, α_ji | Điểm tương thích và trọng số chú ý theo cạnh |
| m, r | Mặt nạ quan sát hoặc vector meta theo ngữ cảnh, loại cạnh one-hot |
| L, K | Số lớp mạng, số bước hoặc bán kính ngữ cảnh walk |
'''
    write(n,s)

    equation_map={}
    for chapter,n in ((1,'02_ch1.txt'),(3,'04_ch3.txt')):
        s=read(n)
        keys=re.findall(r'^@EQ (\S+)',s,re.M)
        assert len(keys)==len(set(keys))
        numbering={key:f'{chapter}.{i}' for i,key in enumerate(keys,1)}
        equation_map.update(numbering)
        def annotate(match):
            key=match[1]; symbols,plain=EXPLAIN[key]
            return f'@EQ {key}\n\nTrong đó, {symbols}\n\n{plain}\n'
        s=re.sub(r'^@EQ (\S+)\s*$',annotate,s,flags=re.M)
        write(n,s)
    import json
    write('equation_numbers.json',json.dumps(equation_map,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__': main()
