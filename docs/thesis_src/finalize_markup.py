"""Finalize narrative references and the chapter-local exhibit numbering."""
from pathlib import Path
import re

from revise_prompt_f import read, write, replace

READ_TABLE = {
    'Vị trí':'Các hướng trước giải quyết từng lát cắt của sự cố. Khoảng trống của đề án nằm ở việc nối bằng chứng, xếp hạng và từ chối trong cùng một quy trình.',
    'Bốn cách':'P1 yêu cầu cùng đối tượng chấm. P2 còn cần căn chỉnh dữ liệu giữa nhiệm vụ, trong khi P3 cần dự đoán OOF cho tầng kết hợp.',
    'Các công cụ':'Gốc là câu hỏi về thứ hạng, còn ảnh hưởng là câu hỏi theo dịch vụ và horizon. Phân biệt hai đầu ra giúp tránh dùng một thước đo cho hai việc.',
    'Các trạng thái':'Từ chối do thiếu tin cậy và suy giảm do thiếu đầu vào có cách xử lý khác nhau. Cả hai cần lý do mà người vận hành có thể kiểm tra.',
    'Hai corpus':'Nhãn và đơn vị quan sát của hai corpus khác nhau. Corpus B chỉ cung cấp tham chiếu sandbox cho các thí nghiệm so sánh đã khóa.',
    'Từ hạn chế':'Những thay đổi ở Chương 3 xuất phát từ điểm yếu đã quan sát. Mỗi lần bỏ riêng một thành phần giúp kiểm tra giả thuyết tương ứng.',
    'Các nhiệm vụ':'Phát hiện lỗi chấm một cửa sổ, tìm gốc chấm một danh sách ứng viên và ảnh hưởng chấm theo cặp. Hàm mất mát được chọn theo đơn vị của từng việc.',
    'Mốc mạnh nhất':'Mốc là phương pháp tham chiếu đăng ký cho từng nhiệm vụ và phạm vi. Một mô hình đồ thị chỉ có giá trị thực nghiệm khi các đối chứng phù hợp cũng được xét.',
    'Các thành phần':'Lớp điều phối kiểm tra dữ liệu và giữ lý do của mỗi quyết định. Giao diện đọc trạng thái đó để trình bày ca được trả lời hay cần xem xét tiếp.',
    'Môi trường':'Các lượt chạy báo cáo dùng CPU cục bộ. Kết quả thời gian ở phần ứng dụng bao gồm kiểm tra tệp và nạp checkpoint.',
    'Cách chia':'Đếm ca duy nhất riêng với lượt val làm rõ việc lặp ca qua các fold. Corpus B cung cấp một phép kiểm tra độ ổn định theo họ khác với RCAEval.',
    'Quy mô đồ thị':'Sock Shop có đồ thị quan sát dày hơn trên thước đo trung vị. Khoảng cách trong các ca có ảnh hưởng giúp chọn độ sâu thử nghiệm, còn đường kính chỉ mô tả cấu trúc.',
    'Độ dài thực tế':'Walk mới đi được nhiều cạnh hơn, với mức tăng khác nhau giữa hệ thống. Tỷ lệ walk ngắn còn cao ở Train Ticket, phù hợp với đồ thị thưa.',
    'GNN2 – Hit@1':'PPR nâng điểm GATv2 trong bước thử đặc trưng, nhưng bản bỏ cạnh cũng có thể đạt điểm cao hơn. Kết quả này dẫn tới việc giữ đối chứng trong các bước sau.',
    'Kết quả hai mô hình':'GATv2 FULL cải thiện đáng kể so với GATv2 cũ ở tìm gốc, với nhiều thay đổi cùng lúc. So cùng bộ đặc trưng với MLP giúp xem phần truyền tin còn có ích bao nhiêu.',
    'GNN2 – ablation':'Bỏ toàn bộ đặc trưng walk làm giảm Hit@1 trên cả hai trục. Bỏ PPR cũng làm điểm giảm, nhưng các mô hình đối chứng có thể dùng thông tin trùng nhau.',
    'So sánh các cách':'P1 đứng đầu các cách fusion đã chạy cho GNN2 trên hai trục. P2 dừng ở điều kiện dữ liệu, vì vậy không có điểm để so trực tiếp.',
    'P3 Late Fusion':'Dense nhạy với bài toán và nguồn bên dưới. Các biến thể bỏ, xáo hoặc bỏ hẳn kênh GATv2 giúp tách những thay đổi khác nhau.',
    'Trọng số học':'Trọng số đo cách P1 phối hợp các điểm đã chuẩn hóa. Một trọng số dương cần được đọc cùng đối chứng cạnh trước khi diễn giải vai trò của truyền tin.',
    'Độ ổn định':'Kết quả GNN2 Corpus B vẫn đổi theo seed. P1 có SD thấp hơn Dense trên các lượt ghi trong bảng.',
    'Kết hợp có cổng':'Một cổng có thể khá hơn ở một trục rồi mất điểm ở trục khác. Không biến thể nào đạt điều kiện thay P1 khi xét chung hai trục.',
    'Trọng số trung bình':'Các cổng phân bổ trọng số khác nhau theo nhiệm vụ và hệ thống. Phân phối trọng số mô tả mô hình đã học, còn đối chứng cho biết hệ quả lên điểm.',
    'Chọn phương pháp':'P1 được chọn cho phát hiện lỗi và tìm gốc. Phân tích ảnh hưởng giữ max_z sớm và vai trò dịch vụ giữ resolver.',
    'Kết quả sản phẩm':'Độ chính xác và coverage phải được đọc cùng nhau. Resolver đạt độ đúng cao trên phần trả lời nhưng trả lời ít dịch vụ hơn các công cụ phát hiện và tìm gốc trả lời ca.',
    'Cấu hình đã đóng':'Temperature và ngưỡng được đóng băng theo từng nhiệm vụ. Giá trị ghi trong bảng là cấu hình sản phẩm chứ không phải ngưỡng tối ưu riêng trên từng val.',
    'Tóm tắt câu trả lời':'Kết quả tích cực rõ nhất nằm ở cải thiện thứ hạng GNN2 và cách sử dụng điểm có từ chối. Cổng nghiên cứu về truyền tin vẫn chưa qua.',
    'Thời gian xử lý':'Các số đo tiến trình đã khởi động cho thấy P1 xử lý nhanh hơn Dense. Ca kiểm tra giới hạn dùng đồ thị mở rộng để kiểm tra khả năng chạy, không thêm bằng chứng về độ đúng.',
    'Kịch bản sử dụng':'Trạng thái hiển thị giúp phân biệt các ca có kết quả, ca thiếu đặc trưng và ca bị từ chối. Đường gọi minh họa chỉ mô tả tuyến đã quan sát.',
}


def cleanup_content():
    n='03_ch2.txt';s=read(n)
    s=replace(s,'RCAEval v2 [20] được phát hành','### 2.3.2.','''RCAEval v2 [20] có ba hệ thống mẫu: Online Boutique (OB), Sock Shop (SS) và Train Ticket (TT). Danh mục development gồm 375 ca RE1, 270 ca RE2 và 90 ca RE3. Nhãn dịch vụ gốc lấy từ thông tin tiêm lỗi. Mức độ sẵn có của metric, log và trace khác nhau theo từng tập con.''')
    s=replace(s,'@T Bảng 2.3.','## 2.4.','''@T Bảng 2.3. Hai corpus sandbox

| Tập | Đơn vị | Vai trò trong đề án |
|---|---|---|
| Corpus A | Lịch sử thực thể từ sandbox | Bối cảnh phát triển ban đầu của nhận diện vai trò |
| Corpus B | Sự cố Kubernetes xác minh bởi bộ tiêm lỗi | Development đối chiếu mức ổn định khi giữ riêng họ kịch bản |

@NOTE Họ kịch bản cho biết những lần chạy chia sẻ cách sinh lỗi nào. Khi giữ riêng một họ, các lần chạy tương tự không được đưa sang phần học của cùng lượt chấm.''')
    s=s.replace('P1: cộng logit GATv2 với RF, max_z, PPR trong cùng nhiệm vụ','P1: cộng logit các nguồn phù hợp trong cùng nhiệm vụ')
    s=s.replace('Mạng kết hợp dùng lối tắt không cần đồ thị','Cần đối chứng xem mạng kết hợp dựa vào nguồn nào')
    write(n,s)

    n='05_ch4.txt';s=read(n)
    s=re.sub(r'^\| Máy chạy .*$', '| Máy chạy | Máy cá nhân Windows, suy luận và huấn luyện bằng CPU |',s,flags=re.M)
    s=re.sub(r'^\| Thư viện chính .*$', '| Thư viện chính | PyTorch, PyTorch Geometric, scikit-learn, NumPy, PyArrow |',s,flags=re.M)
    s=re.sub(r'^\| Ứng dụng .*$', '| Ứng dụng | FastAPI, uvicorn và giao diện web chạy cục bộ |',s,flags=re.M)
    s=re.sub(r'^\| Kiểm thử .*$', '| Kiểm thử | pytest và jsonschema |',s,flags=re.M)
    s=re.sub(r'^\| LLM cục bộ .*\n','',s,flags=re.M)
    s=s.replace('221 / 295 | GNN0, GNN1, GNN2, GNN-P','221 / 295 | GNN1, GNN2, GNN-P')
    s=s.replace('Một kết quả dương','Một kết quả dương')
    s=s.replace('**GATv2 có đóng góp thật trong P1:**','**P1 sử dụng kênh điểm GATv2:**')
    s=s.replace('Khi ghép với RF, GATv2 mang thông tin mà RF không có.','Trọng số này mô tả đầu vào được dùng. Cần xét đối chứng để quy phần cải thiện cho truyền tin.')
    s=s.replace('**Nhưng phần đóng góp đến chủ yếu từ đặc trưng đồ thị, không phải từ truyền tin:**','**Đối chứng fusion chưa chứng minh đóng góp riêng của truyền tin:**')
    s=s.replace('Lý do: bản bỏ cạnh vẫn dùng đặc trưng random walk (PPR) tính từ cạnh.','Đối chứng thay logit GATv2 và vẫn giữ đặc trưng walk ở các nguồn theo hợp đồng thí nghiệm. So sánh này chưa tách định lượng phần tăng riêng của từng nguồn.')
    s=re.sub(r'^@NOTE kết hợp nhiều .*$', '@NOTE P1 tổng hợp các nguồn quan sát. Trọng số cho thấy từng điểm đi vào kết quả ra sao. Thay điểm từ bản bỏ cạnh giúp kiểm tra riêng ảnh hưởng của truyền tin.',s,flags=re.M)
    s=s.replace('P1 là phương pháp tốt nhất cho GNN2 và vượt mốc mạnh nhất có ý nghĩa thống kê','P1 đạt điểm cao nhất trong các cách fusion được xét cho GNN2 và vượt mốc RF_full đăng ký')
    s=s.replace('tăng Hit@1 tìm gốc khoảng 0,10 so với GATv2 cũ','tăng Hit@1 tìm gốc khoảng 0,10 so với GATv2 cũ trong phép so sánh hai cấu hình')
    s=s.replace('chỉ dùng để chấm. Khoảng tin cậy','chỉ dùng để chấm từng lượt. Tổng hợp development vẫn được dùng để chọn phương pháp. Khoảng tin cậy')
    s=s.replace('với ý nghĩa thống kê','với khoảng bootstrap ghép cặp theo fold dương')
    s=s.replace('Công cụ tìm gốc (GNN2, P1) đúng 86–88% khi chuyển sang loại lỗi hoặc hệ thống chưa từng thấy','Công cụ tìm gốc (GNN2, P1) đúng 86–88% trên các lượt val giữ riêng loại lỗi hoặc hệ thống')
    s=replace(s,'Chương 4 cho thấy:','__END__','') if '__END__' in s else s[:s.index('Chương 4 cho thấy:')]+'''Việc sửa walk tạo ra một bộ đặc trưng cấu trúc tốt hơn cho tìm gốc. Từng phép loại bỏ đã định lượng phần giảm khi bỏ walk, nhưng đối chứng của P1 vẫn chưa chứng minh được lợi ích riêng của truyền tin. P1 cho phát hiện lỗi và xếp hạng gốc, max_z cho ảnh hưởng và resolver cho vai trò tạo thành bản sản phẩm đã khóa. Độ chính xác trên phần được trả lời, độ phủ và giới hạn kiểm định chéo cần được đọc cùng nhau.'''
    write(n,s)

    for n in ('01_modau.txt','04_ch3.txt','06_ketluan.txt'):
        s=read(n)
        s=s.replace('chỉ trên development với giao thức giữ riêng theo họ; các tập holdout đã mở một lần chỉ dùng làm tham chiếu','development – kiểm định chéo theo hệ thống và loại lỗi; các kết quả sandbox chỉ dùng làm tham chiếu')
        s=s.replace('Đối chứng bỏ cạnh cho thấy phần cải thiện đến chủ yếu từ đặc trưng random walk','Loại bỏ đặc trưng random walk làm Hit@1 giảm trong GATv2 FULL')
        s=s.replace('đóng góp chủ yếu từ đặc trưng đồ thị','giá trị của đặc trưng đồ thị trong thí nghiệm loại bỏ')
        s=s.replace('Hiệu chỉnh nhiệt độ và chọn ngưỡng tin cậy sao cho', 'Hiệu chỉnh nhiệt độ và chọn ngưỡng trên phần fit sao cho')
        write(n,s)


def number():
    for ch,n in enumerate(('02_ch1.txt','03_ch2.txt','04_ch3.txt','05_ch4.txt'),1):
        lines=read(n).splitlines()
        figures={};tables={};next_f=1;next_t=1
        for i,line in enumerate(lines):
            if line.startswith('@IMG '):
                fid=f'{ch}.{next_f}';next_f+=1
                original=re.search(r'Hình (\d+\.\d+|\{FIG\})\.',line)
                if not original: raise ValueError(line)
                if original[1]!='{FIG}':figures[original[1]]=fid
                lines[i]=line[:original.start()]+'Hình '+fid+'.'+line[original.end():]
                if original[1]=='{FIG}':
                    j=max(j for j in range(i) if '{FIG}' in lines[j]);lines[j]=lines[j].replace('{FIG}',fid)
            if line.startswith('@T '):
                m=re.search(r'Bảng (\d+\.\d+)\.',line)
                tid=f'{ch}.{next_t}';next_t+=1;tables[m[1]]=tid
                lines[i]=line[:m.start()]+'Bảng '+tid+'.'+line[m.end():]
        out=[]; pending_table=None
        for line in lines:
            if pending_table and not line.startswith('|') and any(x.startswith('|') for x in out[-1:]):
                comment=next((v for key,v in READ_TABLE.items() if pending_table.startswith(key)),None)
                if comment is None: raise ValueError(pending_table)
                out.extend(['','**Đọc bảng:** '+comment,'']); pending_table=None
            if line.startswith('@T '):
                ident,title=line[3:].split('. ',1)
                pending_table=title
                out.extend(['',f'{ident} trình bày {title[0].lower()+title[1:]}.',''])
            elif line.startswith('@IMG '):
                m=re.search(r'Hình (\d+\.\d+)\. (.*)',line)
                if not any(f'Hình {m[1]}' in q for q in out[-4:]):
                    title=m[2]
                    out.extend(['',f'Hình {m[1]} minh họa {title[0].lower()+title[1:]}.',''])
            elif not line.startswith('@PENDING') and 'Hình' not in line:
                line=re.sub(r'Bảng (\d+\.\d+)',lambda m:'Bảng '+tables.get(m[1],m[1]),line)
            out.append(line)
        write(n,'\n'.join(out).rstrip()+'\n')


if __name__=='__main__':
    cleanup_content()
    number()
