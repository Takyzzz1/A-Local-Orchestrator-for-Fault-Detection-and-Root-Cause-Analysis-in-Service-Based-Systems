from pathlib import Path


def replace_once(path: str, old: str, new: str) -> None:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if old not in text:
        if new in text:
            return
        raise RuntimeError(f"Expected paragraph not found in {path}: {old[:100]!r}")
    p.write_text(text.replace(old, new, 1), encoding="utf-8")


p = Path("docs/thesis_src/00_front.txt")
s = p.read_text(encoding="utf-8")
s = s.replace(
    "Tập kiểm tra độc lập trên Hotel Reservation là thiết kế đánh giá tiếp theo và chưa có kết quả.",
    "Chưa có tập kiểm tra độc lập. Quy trình tự thu trên Hotel Reservation mới đạt kiểm tra kỹ thuật về trace và log; pilot tiêm lỗi chưa hợp lệ nên chưa có ca kiểm tra để chấm.",
)
p.write_text(s, encoding="utf-8")

replace_once(
    "docs/thesis_src/01_modau.txt",
    "- Dữ liệu gồm RCAEval dùng cho phát triển và một tập kiểm tra độc lập dự kiến thu trên cụm Kubernetes riêng.",
    "- Toàn bộ 735 ca RCAEval hiện dùng cho development và kiểm định chéo. Chưa có tập kiểm tra độc lập; việc thu ca mới trên Kubernetes là hướng phát triển.",
)
replace_once(
    "docs/thesis_src/02_ch1.txt",
    "Kubernetes [33] là môi trường triển khai các hệ thống RCAEval và cụm riêng dự kiến dùng cho Hotel Reservation. Đồ thị chẩn đoán biểu diễn các dịch vụ ứng dụng.",
    "Kubernetes [33] là môi trường triển khai các hệ thống RCAEval và cụm Hotel Reservation dùng để kiểm tra kỹ thuật thu telemetry trong đề án. Cụm này chưa tạo được tập ca lỗi hợp lệ để đánh giá mô hình. Đồ thị chẩn đoán biểu diễn các dịch vụ ứng dụng.",
)

p = Path("docs/thesis_src/03_ch2.txt")
s = p.read_text(encoding="utf-8")
start = s.index("## 2.3. Dữ liệu và cách tạo dữ liệu")
end = s.index("## 2.4.", start)
section = """## 2.3. Dữ liệu và cách tạo dữ liệu

Toàn bộ 735 ca RCAEval là dữ liệu development của đề án. Các kết quả được báo cáo bằng kiểm định chéo theo hệ thống và theo loại lỗi; chúng không phải kết quả trên một tập kiểm tra độc lập. Danh mục từng được gọi là holdout trùng 735/735 ID với tập development nên đã bị hủy. Cụm Kubernetes riêng mới được dùng để kiểm tra hạ tầng thu telemetry; chưa có ca tiêm lỗi hợp lệ để chấm mô hình.

### 2.3.1. Lấy bộ dữ liệu RCAEval

RCAEval [20] do nhóm tác giả benchmark thu thập và công bố trên Zenodo [37] cùng Hugging Face. Nhóm tác giả triển khai Online Boutique, Sock Shop và Train Ticket trên Kubernetes, tạo tải ngẫu nhiên 10–200 yêu cầu mỗi giây rồi đưa lỗi vào một dịch vụ đang chạy. Lỗi tài nguyên dùng stress-ng, lỗi mạng dùng tc, còn F1–F5 là lỗi mã nguồn được tạo bằng cách sửa mã dịch vụ. Metric được thu qua Prometheus, cAdvisor và Istio [40]; log qua Vector và Loki [41, 42]; trace qua Jaeger [39]. Đề án dùng dữ liệu và nhãn của benchmark, không tự tiêm thêm lỗi vào RCAEval.

Chín gói nguồn gồm ba tập con nhân ba hệ thống được kiểm bằng MD5. Mỗi ca là một thư mục theo mẫu tập_dịch_vụ_lỗi_lần, ví dụ re1ob_adservice_cpu_1. Thư mục chứa chuỗi metric và inject_time.txt ghi thời điểm đưa lỗi theo Unix time. RE2 và RE3 có logs.csv; traces.csv có ở Online Boutique và Train Ticket, không có ở Sock Shop. RE1 chỉ có metric. Gốc và loại lỗi được đọc từ định danh ca. Dữ liệu được chuyển từ CSV/JSON sang Parquet và đối chiếu số dòng sau chuyển đổi.

@T Bảng 2.3. Cách RCAEval phân chia dữ liệu
| Tập con | Hệ thống | Kiểu lỗi | Dịch vụ đích mỗi hệ thống | Lặp lại | Số ca mỗi hệ thống | Tổng | Telemetry |
| RE1 | OB, SS, TT | CPU, MEM, DISK, DELAY, LOSS | 5 | 5 lần mỗi cặp lỗi–dịch vụ | 125 | 375 | Metric |
| RE2 | OB, SS, TT | CPU, MEM, DISK, SOCKET, DELAY, LOSS | 5 | 3 lần mỗi cặp lỗi–dịch vụ | 90 | 270 | Metric, log; trace ở OB và TT |
| RE3 | OB, SS, TT | F1–F5 (OB), F1–F4 (SS, TT) | theo benchmark | theo benchmark | 30 | 90 | Metric, log; trace ở OB và TT |

**Đọc bảng:** RCAEval được tổ chức theo tập con, hệ thống, kiểu lỗi và dịch vụ đích. Các lần lặp cùng cặp lỗi–dịch vụ có thể tương tự nhau; vì vậy phép chia được nhóm theo hệ thống hoặc loại lỗi, không chia ngẫu nhiên từng ca.

### 2.3.2. Chuyển đổi thành snapshot

Mốc tương đối lấy từ inject_time; các cửa sổ gồm đầu trái và loại đầu phải.

@T Bảng 2.4. Cửa sổ thời gian so với thời điểm đưa lỗi
| Cửa sổ (giây) | Mục đích |
| −180 đến −60 | Tính trung vị nền và thang đo robust |
| −60 đến 0 | Mẫu bình thường của T1 |
| 0 đến +60 | Mẫu sự cố của T1 và đầu vào sớm của T2, TP |
| +61 đến +181 | Tạo nhãn TP; mô hình không được dùng |

Mỗi ca giữ một đồ thị đầy đủ; các khung thời gian là lát cắt đặc trưng trên cùng đồ thị. Quan hệ gọi quan sát được lấy từ span cha–con của hai dịch vụ khác nhau, khi span kết thúc trước lúc đưa lỗi. Cạnh lấy từ tài liệu kiến trúc mang nguồn riêng, không trộn lẫn với cạnh quan sát. RE1 không có trace ở cả ba hệ thống; RE2 và RE3 không có trace ở Sock Shop, nên các trường hợp này chỉ có cạnh tài liệu. Metric được gom thành bảy kênh: lưu lượng, lỗi, độ trễ, CPU, bộ nhớ, đĩa và mạng. Robust z được tính theo khung 15 hoặc 30 giây, chặn ở 30 và có cờ dữ liệu. PPR và RWPE được tính trên đồ thị tương ứng.

T0 lấy vai trò từ tài liệu kiến trúc. T1 phân biệt cửa sổ bình thường và cửa sổ sự cố. T2 dùng dịch vụ bị tiêm lỗi làm nhãn gốc. TP xét dịch vụ có thể tới từ gốc và có độ lệch từ 3 trong hai khung muộn liên tiếp; dịch vụ thiếu số đo được loại khỏi mẫu số. Kiểm tra cutoff xác nhận đặc trưng không dùng dữ liệu sau +60 giây và cạnh quan sát chỉ dùng span kết thúc trước thời điểm tiêm.

@IMG fig_rcaeval_xuly_chia_3khung.png | 16 | Hình 2.1. Từ dữ liệu RCAEval đến snapshot và phạm vi đánh giá development

### 2.3.3. Chia tập development ba tầng

Phép chia có hai trục ngoài và một lớp cross-fit bên trong phần fit. Trục giữ riêng hệ thống có 3 fold; trục giữ riêng loại lỗi có 11 fold. Trong mỗi fold, nhóm được giữ lại là val ngoài; các ca còn lại tạo phần train ngoài. Với ví dụ giữ lại Online Boutique, 245 ca OB nằm ở val ngoài và 490 ca SS+TT ở train ngoài. Phần train ngoài dùng split lồng đã lưu: 396 ca fit và 94 ca val. Việc tạo bảng dưới đây chỉ đọc provenance đã lưu; không tính lại hay tự gán fold.

@IMG fig_split_3tang.png | 16 | Hình 2.2. Ba tầng chia dữ liệu trong ví dụ giữ lại Online Boutique

Tầng cross-fit P1 áp dụng riêng lên 396 ca inner-fit: GroupKFold hai lượt, ghi crossfit_fold 0 hoặc 1 để xác định lượt val; lượt còn lại là fit. Ca inner-val 94 dòng không thuộc cross-fit và có crossfit_fold NULL. Trong quy trình đã lưu, các mô hình nền được fit trên inner-fit; điểm OOF cross-fit của inner-fit dùng để học trọng số P1. Nhiệt độ T và ngưỡng γ* được fit từ điểm P1 OOF và nhãn tương ứng của inner-fit; inner-val và val ngoài không dùng để học chúng. Mỗi val ngoài chỉ dùng để chấm lượt đó.

Bản xuất metadata data/final_v1/ không chứa telemetry hay thay đổi nhãn. train.parquet có 8.820 dòng membership (735 × 12 lượt train ngoài), validate.parquet có 1.470 dòng (735 × 2 trục val), cases_index.parquet có 735 ca duy nhất. SHA-256 lần lượt là 211fb501b6381135e981890e00c2b82ed6bdcf6e99e8c53123eb0a1e70bfc591, 7f80e03c3575d202af986ec4ecc2d181c019b30e4f8bea616df4e3bdad5c4bb4 và 8680bf6c7ee60fbd0647979c8f1a78fa25fe9d72b512f42347f7e5c3344a61ef. FREEZE v1 có SHA-256 83105469ace4b8325c0bab8afb8393abc4b985440e68d042207c47a94529c2f5. README_final_v1.md mô tả schema và kiểm tra; danh mục holdout bị hủy do trùng 735/735 ID với development, nên không có tập kiểm tra RCAEval độc lập.

### 2.3.4. Kiểm tra hạ tầng tự thu telemetry trên Kubernetes

Hotel Reservation thuộc DeathStarBench [38] được triển khai trên cụm kind với mã nguồn tại commit 6ecb09706140f8730b5385c08f1386c654c3c526. Đây là bước kiểm tra hạ tầng, không phải bộ dữ liệu đánh giá: chưa có ca lỗi hợp lệ, chưa niêm phong nhãn và chưa chấm FREEZE v1.

1) **Quan sát metric, trace và log.** Prometheus/cAdvisor thu metric; Jaeger 1.41 thu trace với sampling 100%; Vector chuyển log container sang Loki. Jaeger 1.41 được dùng vì cấu hình Hotel dựa trên jaeger-client-go gửi agent UDP 6831, còn Jaeger 1.65 trong môi trường này không cung cấp agent UDP cần thiết. Các image và phiên bản được ghim trong VERSIONS.lock.
2) **Kiểm tra tải bình thường.** Một kiểm tra kỹ thuật gửi 2.400 yêu cầu trong 120 giây ở tốc độ 20 yêu cầu/giây; cả 2.400 phản hồi đều HTTP 200. Jaeger xuất 2.400 trace, 26.240 span, đủ span của 8/8 dịch vụ ứng dụng trong mỗi phút và quan sát được 7/7 cạnh gRPC đã đăng ký. Bộ đếm Jaeger ghi 0 span bị loại do hàng đợi đầy, lỗi gửi hoặc kích thước quá lớn. Đây là QC trace không có tiêm lỗi.
3) **Kiểm tra log.** Trong lượt sanity một phút, exporter Loki tạo sáu dòng MongoDB và khớp chính xác với kubectl logs của cùng khoảng thời gian/pod. Kiểm tra này xác nhận đường xuất ở phạm vi đã thử, không khẳng định đã kiểm tra độ phủ log của một ca lỗi đầy đủ.
4) **Pilot tiêm lỗi.** Pilot CPU-search đầu tiên không đạt điều kiện hiệu lực: mức tăng quan sát được là 0,2662 core, thấp hơn ngưỡng đăng ký 0,8 core. Chỉ 30 giây tải lỗi được chạy; không xuất dữ liệu ca và không chấm mô hình. Hai pilot DELAY-geo và LOSS-reservation không chạy. Một lượt calibration riêng sau đó bị dừng vì runner không thu hồi PID zombie; các kiểu lỗi còn lại chưa được hiệu chỉnh. Vì vậy cơ chế tiêm cần sửa trước khi thu dữ liệu.

Cụm Hotel đã được dừng và đặt restart=no để giữ nguyên trạng thái trong khi hoãn chiến dịch. Không có tập test ngoài, không có nhãn nào được niêm phong và không có kết quả mô hình nào từ pilot. Quy trình thu dữ liệu có thể tiếp tục sau khi runner được sửa, các cơ chế được calibration, đăng ký trước và pilot đạt cổng kỹ thuật.

@IMG fig_test_k8s_3khung.png | 16 | Hình 2.3. Quy trình tự thu dữ liệu: hạ tầng đã kiểm tra, chưa có ca test hợp lệ

### 2.3.5. Hướng mở rộng dữ liệu

Hotel Reservation được dự kiến dùng cho tập kiểm tra độc lập trong tương lai; Robot Shop và TeaStore có thể bổ sung vai trò dịch vụ khác. Chưa có dữ liệu mới nào từ các hệ thống này được dùng để huấn luyện hay chấm kết quả trong đề án hiện tại.

@T Bảng 2.5. Hệ thống dự kiến cho hướng mở rộng
| Hệ thống | Lĩnh vực và nghiệp vụ | Thành phần có thể bổ sung cho T0 | Trạng thái |
| Hotel Reservation | Đặt phòng: tìm, gợi ý, đăng nhập, đặt | memcached, MongoDB | Hạ tầng QC xong; chưa có ca test hợp lệ |
| Robot Shop | Thương mại nhiều ngôn ngữ: danh mục, giỏ hàng, giao hàng, thanh toán | nginx, MySQL, MongoDB, Redis, RabbitMQ | Chưa triển khai |
| TeaStore | Cửa hàng Java: duyệt, gợi ý, đăng nhập, mua | registry, auth, persistence | Chưa triển khai |

Khảo sát nguồn ngoài cũng chưa tạo kết quả đánh giá. Gói AnoMod đã kiểm kê không chứa SocialNetwork mà chứa TrainTicket, đồng thời không cung cấp trường gốc và thời điểm tiêm đủ căn cứ cho yêu cầu này; vì vậy không có ca AnoMod SocialNetwork đủ điều kiện. Eadro SocialNetwork có 36 bản ghi tiêm lỗi, nhưng việc đối chiếu cửa sổ bình thường còn chờ xác nhận; không ca nào đủ phần thời gian sau lỗi cho TP theo tiêu chí đã đặt. Dung lượng tổng GAIA MicroSS chưa xác minh được từ metadata. Các nguồn này chỉ là hướng thu thập/đánh giá tiếp theo, không phải dữ liệu đã chấm [43]–[46].

## 2.4."""
s = s[:start] + section + s[end + len("## 2.4.") :]
p.write_text(s, encoding="utf-8")

replace_once(
    "docs/thesis_src/05_ch4.txt",
    "@NOTE kết quả sản phẩm đọc như sau: khi gặp một sự cố ở hệ thống chưa từng thấy, công cụ tìm gốc trả lời 99,6% số ca và đúng 88,3% trong số đó; các ca còn lại được báo \"chưa đủ chắc chắn\" để người vận hành tự kiểm tra.",
    "@NOTE Trên trục giữ riêng hệ thống trong kiểm định chéo development, cấu hình P1 trả lời 99,55% ca và đạt 88,31% Hit@1 trên phần được trả lời. Đây là kết quả gộp của ba fold hệ thống trên RCAEval, không phải xác nhận độc lập trên hệ thống mới.",
)

Path("docs/thesis_src/06_ketluan.txt").write_text(
"""# KẾT LUẬN VÀ KIẾN NGHỊ

## 1. Kết quả đạt được

Đề án xây dựng LogRCA Workbench để tiếp nhận snapshot vận hành, tổng hợp tín hiệu metric và quan hệ gọi, rồi đưa ra các dịch vụ cần kiểm tra trước. Workbench hiển thị ứng viên, mức tin cậy và bằng chứng sẵn có; khi thiếu bằng chứng, công cụ trả lời “chưa đủ chắc chắn”. Đây là công cụ hỗ trợ điều tra ở chế độ chỉ đọc, không tự thực hiện hành động khắc phục.

Trên 735 ca RCAEval dùng cho development, P1 đạt Hit@1 0,8607 khi giữ riêng loại lỗi và 0,8814 khi giữ riêng hệ thống. Đây là kết quả kiểm định chéo trên ba hệ thống và 11 loại lỗi; danh mục từng được gọi là holdout trùng 735/735 ID nên không có phép thử độc lập. Kết quả trên tập mới và trên hệ thống mới vì vậy chưa được xác nhận.

Với T1, độ đúng trên phần được trả lời là 79,78% và 85,88% theo hai trục. TP hiện dùng max_z sớm để dự báo cặp dịch vụ–horizon; đây là lựa chọn ổn định trong các phương án đã thử, nhưng dự báo vẫn cần được đối chiếu bằng dữ liệu độc lập. T0 giữ resolver luật làm nhánh chính, còn nhãn vai trò chưa phủ mọi dịch vụ. T4 cung cấp hướng kiểm tra theo playbook; đề án chưa đo hiệu quả phục hồi sau khi thực hiện hành động.

Quá trình tự thu trên Hotel Reservation đã xác nhận được đường telemetry kỹ thuật ở tải bình thường: 2.400/2.400 phản hồi HTTP 200, 26.240 span, 8/8 dịch vụ và 7/7 cạnh gRPC đăng ký được quan sát. Đây không phải dữ liệu lỗi. Pilot CPU-search không qua ngưỡng hiệu lực, nên chưa có tập test tự thu và chưa có kết quả chấm FREEZE v1 trên dữ liệu ngoài.

## 2. Đóng góp của đề án

Về phương pháp, đề án đặt các mô hình và cách kết hợp điểm trên cùng giao thức chia nhóm, fit phần hiệu chỉnh trên dữ liệu học và báo cáo kết quả cùng độ phủ. Các đối chứng bỏ cạnh và xáo cạnh giúp tách đóng góp của đầu vào random walk khỏi bằng chứng về truyền tin. Kết quả cho thấy đặc trưng walk làm thay đổi rõ điểm của mô hình, trong khi lợi ích riêng của truyền tin trên đồ thị RCAEval thưa chưa được chứng minh.

Về thực nghiệm, đề án ghi rõ phạm vi kết luận: các điểm số hiện tại là kiểm định chéo trên toàn bộ RCAEval đã dùng cho phát triển. Kết quả âm, hạn chế dữ liệu và pilot không hợp lệ đều được giữ lại để tránh diễn giải quá mức.

Về sản phẩm, đề án bàn giao mã nguồn và Workbench cục bộ cùng cấu hình sản phẩm, metadata chia tập, kết quả development và hướng dẫn tái lập. Sản phẩm không kèm một tập kiểm tra độc lập đã thu và chấm.

## 3. Hạn chế

- Không có tập kiểm tra độc lập ngoài RCAEval. Việc chọn mô hình và báo cáo đều dùng cùng 735 ca theo kiểm định chéo, nên chưa đo được hiệu năng trên nguồn dữ liệu mới.
- Đồ thị RCAEval thưa: Online Boutique và Train Ticket có trung vị 0 cạnh gọi. Vì vậy, khả năng kết luận về lợi ích riêng của truyền tin còn hạn chế.
- T0 chỉ có 89 dịch vụ được gán nhãn; resolver luật chưa bao phủ mọi dịch vụ. Nhãn ảnh hưởng của TP được tạo từ metric và cần kiểm chứng bằng quan sát độc lập.
- T4 mới đánh giá dự đoán họ lỗi, không đánh giá thời gian phục hồi hoặc mức cải thiện sau khi làm theo playbook.
- Hạ tầng thu Hotel đã qua kiểm tra trace và sanity log, nhưng cơ chế tiêm CPU chưa đạt ngưỡng và runner có lỗi cleanup trong calibration. Chưa thu ca lỗi hợp lệ.
- Khảo sát external chưa tạo tập sẵn sàng chấm: AnoMod được tải không có SocialNetwork theo phạm vi yêu cầu; Eadro cần xác nhận ghép cửa sổ bình thường; dung lượng/giấy phép GAIA còn chưa rõ.

## 4. Kiến nghị và hướng phát triển

1. Sửa và kiểm định runner tiêm lỗi trên pod hiệu chỉnh riêng, xác nhận cleanup và ngưỡng hiệu lực cho từng loại lỗi; chỉ sau đó mới chạy lại pilot Hotel theo giao thức đăng ký trước.
2. Thu tập kiểm tra mới có nhãn gốc và telemetry đầy đủ trên Hotel Reservation và Social Network. Niêm phong danh sách ca, hash dữ liệu và giao thức trước khi chấm FREEZE v1 một lần.
3. Hoàn tất kiểm tra khả năng dùng Eadro SocialNetwork và truy vấn metadata GAIA MicroSS; chỉ đưa ca vào đánh giá khi cửa sổ thời gian, danh mục dịch vụ và nhãn gốc đã xác minh. Không dùng gói AnoMod hiện tại làm SocialNetwork.
4. Tái lập quy trình thu trên Robot Shop, TeaStore và các hệ thống phù hợp khác để tăng độ đa dạng vai trò dịch vụ cho T0 và tăng số quan hệ gọi quan sát được.
5. Thu thập sự cố thực tế có nguồn gốc nhãn rõ ràng; tách chúng khỏi test và chỉ dùng cho huấn luyện theo giao thức khóa trước.
6. Chỉ xem xét thay cấu hình sản phẩm sau khi mô hình mới được đăng ký, so sánh với FREEZE v1 trên dữ liệu độc lập và báo cáo đầy đủ kết quả âm.
""",
    encoding="utf-8",
)
