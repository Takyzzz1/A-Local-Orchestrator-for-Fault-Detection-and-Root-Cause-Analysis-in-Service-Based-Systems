# Prompt G – Đăng ký trước T4

Phạm vi development – kiểm định chéo, 735 ca. Dùng đúng danh sách fit/val và thứ tự ứng viên của artefact Prompt A–C, xác minh với SPLITS.json. Chấm riêng 3 fold hệ thống và 11 fold loại lỗi, seed 1305–1307. Giữ FREEZE v1. Gốc oracle chỉ dùng đối chứng. Gốc P1 lấy argmax của điểm fit OOF và điểm val lưu sẵn; pipeline chỉ phát hành đề xuất theo họ nếu T2 qua ngưỡng đã khóa.

| Họ T4a | Nhãn RCAEval | Nhóm bằng chứng để tính điểm |
|---|---|---|
| cpu | cpu | cpu |
| memory | mem | memory |
| disk | disk | disk |
| delay | delay | duration |
| connection | loss, socket | network, chỉ là proxy do cache gộp network/socket/bandwidth |
| application | f1, f2, f3, f4, f5 | error; thêm z-score mẫu log lỗi khi đầu vào có thống kê cửa sổ tương thích |

Dùng max robust z theo từng kênh qua hai khung 30 giây trong [0, +60) tại dịch vụ ứng viên, giữ thiếu dữ liệu là missing. Bỏ phiếu theo kênh có điểm lớn nhất, thứ tự giải hòa theo bảng. Không có z dương thì từ chối. Channel rate chỉ dùng làm ngữ cảnh. Chỉ thử một luật cố định. Nhãn kiểm tra chỉ được ghép sau khi tạo dự đoán. ACT/T4 không tự chạy hành động.

Hiệu chỉnh theo từng fold và chế độ gốc, dùng tương quan đơn điệu isotonic giữa chênh lệch của hai điểm cao nhất và xác suất đúng trên fit. Chỉ có một kênh quan sát thì dùng điểm chênh lệch bằng 0. Chọn ngưỡng tối đa độ phủ với accuracy fit ≥ 0,70. Để cho phép một họ dự đoán, yêu cầu tối thiểu 5 ca fit được trả lời của họ đó và accuracy fit trên chúng ≥ 0,70. Tính lại điều kiện accuracy chung sau khi áp mặt nạ họ. Không chỉnh dựa trên val. Báo accuracy bắt buộc, ma trận nhầm lẫn có unknown, accuracy chọn lọc, coverage và số từ chối theo họ, fold, trục. Ghi CPU.

T4b dùng danh mục configs/playbook_vi.yaml. Rủi ro tăng dần theo thấp, trung bình, cao. T2 từ chối chỉ có hướng điều tra. T4a từ chối chỉ có kiểm tra chung. T3 chỉ nhận JSON của T4b. Bộ diễn đạt được giới hạn vào các mệnh đề đã được cho phép, sai schema hoặc có thông tin ngoài JSON thì dùng mẫu cố định. Tỷ lệ vi phạm tính trên số ca thực sự được thử qua Qwen cục bộ. Các nút duyệt chỉ ghi vào báo cáo. Đánh giá không thực thi hành động.

## SHA-256 đầu vào

- `2e6db4a7ffc6e30a2960a91502ee0bc03c08e34d7443ae289e29963050538a3a`  `runs/rcaeval-v2/gnn-app/TEMPORAL_FEATURES.pkl`
- `976b54998b373e8a6e4307dbc58696205bf71a7189e3d9fca3b92c4a22f4f0ba`  `runs/rcaeval-v2/gnnp-v2/A1_TARGETS.jsonl`
- `1159047f167a695c9fe77b2a5bc4e97c2050f56dfe278ba1ae057070e610abe9`  `runs/rcaeval-v2/gnn12-phaseA/SPLITS.json`
- `7e59012f511b918a4598cfedb2a2423b419bbe849b86b09af50d725f0e0fef51`  `scripts/prepare_rcaeval_phase1.py`
- `83105469ace4b8325c0bab8afb8393abc4b985440e68d042207c47a94529c2f5`  `experiments/logrca-product-freeze-20261209/FREEZE.json`
- `767ecd2b10c4b1d98ba5e2e0f500cfefc656724e9d20b3d1d1f54fc6338c1385`  `experiments/logrca-product-freeze-20261209/CAL-rcaeval-root-fault_type-cpu-1305.json`
- `08da25f4b2f74a49387e0ebbba5a25bbc7383c88ba160246e859f66c3d036676`  `experiments/logrca-product-freeze-20261209/CAL-rcaeval-root-fault_type-cpu-1306.json`
- `c25cde6d3b9645e5606b750d855b34b652c356238b1a0c9bac05af382e0cb6e3`  `experiments/logrca-product-freeze-20261209/CAL-rcaeval-root-fault_type-cpu-1307.json`
- `8312f0762e07f6866d9ecbd79cc2f625b3ec99ba0cd03b55b90f8413b0346c6d`  `experiments/logrca-product-freeze-20261209/CAL-rcaeval-root-fault_type-delay-1305.json`
- `d726adbf7b00521475c7a342bf9ecee31f7a4aaf4529bfc1c595003a9d007f9a`  `experiments/logrca-product-freeze-20261209/CAL-rcaeval-root-fault_type-delay-1306.json`
- `8a6a7108b3dfca18963c06fffd6706c4a119e3e214f12f2ae389c3db2850aaad`  `experiments/logrca-product-freeze-20261209/CAL-rcaeval-root-fault_type-delay-1307.json`
- `97f618a11c8e4df00076c8e17a6adc683e7605925f609ad38700665a87eb3a6c`  `experiments/logrca-product-freeze-20261209/CAL-rcaeval-root-fault_type-disk-1305.json`
- `cfc631aedb9be6c9a1826d1328481ee44ef1a8b9a060efc8024aa748fc5d9c01`  `experiments/logrca-product-freeze-20261209/CAL-rcaeval-root-fault_type-disk-1306.json`
- `2b03a8d9c266191c84d4978d5a9e3ff6a13c76230143492902f265068bd93993`  `experiments/logrca-product-freeze-20261209/CAL-rcaeval-root-fault_type-disk-1307.json`
- `ad96bf73429cbd1f955f5f496347ab18ec94f0eba8a8cd0feec78a2deb393c4a`  `experiments/logrca-product-freeze-20261209/CAL-rcaeval-root-fault_type-f1-1305.json`
- `8048f6fbff55e9547b10f9270f029c8912cceac2cfc11cff604479b2e80e8f6e`  `experiments/logrca-product-freeze-20261209/CAL-rcaeval-root-fault_type-f1-1306.json`
- `d819e674071eac726cff898301655b6d6556e4566bc5d086aac0374e066d9468`  `experiments/logrca-product-freeze-20261209/CAL-rcaeval-root-fault_type-f1-1307.json`
- `cd85d810f8b847dbd30d7f060b4549f957529bebc40b515199d812481da55146`  `experiments/logrca-product-freeze-20261209/CAL-rcaeval-root-fault_type-f2-1305.json`
- `0353dab0f7f26463c9b62db030c64316abf8c5c1c4e65c8e508dae93d1ca8a70`  `experiments/logrca-product-freeze-20261209/CAL-rcaeval-root-fault_type-f2-1306.json`
- `a98c4d01991d3342753b550dcfcffcfe6f1694916a6b17d543852ae1da17bcb4`  `experiments/logrca-product-freeze-20261209/CAL-rcaeval-root-fault_type-f2-1307.json`
- `caa5d4348f941c4c9e1278a38516d15a186f3fd24be453c06a1e45ecb600f99d`  `experiments/logrca-product-freeze-20261209/CAL-rcaeval-root-fault_type-f3-1305.json`
- `4376f98697d508cf908682460cf9f505582c31d1a86cd46a62b0bd832c791936`  `experiments/logrca-product-freeze-20261209/CAL-rcaeval-root-fault_type-f3-1306.json`
- `9fc7612f8de98f1b78fa4fa729a1c287ffaec9cb75c2bcb4cf88c6e3774952e1`  `experiments/logrca-product-freeze-20261209/CAL-rcaeval-root-fault_type-f3-1307.json`
- `13659985072ca732cfd9e7d99357bc4b49e3d2dc6203256a501177f9cef967d8`  `experiments/logrca-product-freeze-20261209/CAL-rcaeval-root-fault_type-f4-1305.json`
- `951a2833a54dc36b08b6764f630da806b718bbbace0c004a11de5d93e259a07a`  `experiments/logrca-product-freeze-20261209/CAL-rcaeval-root-fault_type-f4-1306.json`
- `60db09a7605d69970c7cb876450417a4d4975eae139973336b153e055468b920`  `experiments/logrca-product-freeze-20261209/CAL-rcaeval-root-fault_type-f4-1307.json`
- `4bfba9846b57759ae043fe7930d085ab87228539c7137bce417891a4bf88f7cf`  `experiments/logrca-product-freeze-20261209/CAL-rcaeval-root-fault_type-f5-1305.json`
- `a5c9d2a006083a7004c29c694255fb497fdd57d7e0ece3118db28d982d6ee76e`  `experiments/logrca-product-freeze-20261209/CAL-rcaeval-root-fault_type-f5-1306.json`
- `7e913a503aa6943b5039235384c3482b1b9e5b4787d33b2d48924def1e33e0b5`  `experiments/logrca-product-freeze-20261209/CAL-rcaeval-root-fault_type-f5-1307.json`
- `b9c68302c7ba30c8cf0aae5f15507efba9651c1fc98f1e7aad1c337f88135141`  `experiments/logrca-product-freeze-20261209/CAL-rcaeval-root-fault_type-loss-1305.json`
- `f5181227ef489d5b5297567d7ed0d2d72b317e657330f5df9e1962c3bd12a7d9`  `experiments/logrca-product-freeze-20261209/CAL-rcaeval-root-fault_type-loss-1306.json`
- `970301ac1a5f8fcb3eb4d9e3fa36527127a41a4055f820b62faa15b115bea889`  `experiments/logrca-product-freeze-20261209/CAL-rcaeval-root-fault_type-loss-1307.json`
- `efb914b787ed37708bf970b804997ddb379e83ed28115b935697c72a32fc1b46`  `experiments/logrca-product-freeze-20261209/CAL-rcaeval-root-fault_type-mem-1305.json`
- `c25673fa0d1df931e05deec4d1322badab6e85fdc1c9fbd6241ecfb2a94144b3`  `experiments/logrca-product-freeze-20261209/CAL-rcaeval-root-fault_type-mem-1306.json`
- `1f23985a7021db62d159f17b7e08f861292e6c92ecd676e07032cfa138f0b7a5`  `experiments/logrca-product-freeze-20261209/CAL-rcaeval-root-fault_type-mem-1307.json`
- `f8b42837a87ccdf9e4562628165c339c13ec682d15edc43999b3484284bf7118`  `experiments/logrca-product-freeze-20261209/CAL-rcaeval-root-fault_type-socket-1305.json`
- `857bbbca92d9e781c6217c9ba1ba40de6cf36c2a75873a04c49e5f58af2de1cf`  `experiments/logrca-product-freeze-20261209/CAL-rcaeval-root-fault_type-socket-1306.json`
- `b7c3e824155ebf2a3fa44a9953d34c3b4acbad7bc5a2a416d0f70b7ce5412519`  `experiments/logrca-product-freeze-20261209/CAL-rcaeval-root-fault_type-socket-1307.json`
- `a314a6b7d5533b444ae42728ba4bf7bfe31c6bcd97e69ed772d02e15969a654f`  `experiments/logrca-product-freeze-20261209/CAL-rcaeval-root-system-OB-1305.json`
- `7c685dd3ba655018aa1af82274bdaa60cf9706e904a1bda39969c7e0899fac6c`  `experiments/logrca-product-freeze-20261209/CAL-rcaeval-root-system-OB-1306.json`
- `7e26cd331984eacbdda7017a3b22613a0a60afe454cb54f1fc6893e42cba4db2`  `experiments/logrca-product-freeze-20261209/CAL-rcaeval-root-system-OB-1307.json`
- `7937cbdae1756d37644e5a595067a2e33ead991e890c53f2b7f61e6f9db6992a`  `experiments/logrca-product-freeze-20261209/CAL-rcaeval-root-system-SS-1305.json`
- `22b4ea7617bc1060b92ceaae64f84df8c484c1d4bcb452fe5a2e5c74619cdbe2`  `experiments/logrca-product-freeze-20261209/CAL-rcaeval-root-system-SS-1306.json`
- `8454222f47da856df23cc92b227bf8613fd241da2c6029f5b11c4f7c4d7df126`  `experiments/logrca-product-freeze-20261209/CAL-rcaeval-root-system-SS-1307.json`
- `7d83111a37336fea4c404c15ff0794269313facc9de3ea52c61793bf861f16b3`  `experiments/logrca-product-freeze-20261209/CAL-rcaeval-root-system-TT-1305.json`
- `e224d55241ca24f8792af69dc2377d300f24b4596c6d2676165cf5685fdef2e9`  `experiments/logrca-product-freeze-20261209/CAL-rcaeval-root-system-TT-1306.json`
- `dbbcdd37446a7676b2fd6b176e6fa8d8a4056f48eaa8eefedc1f7b967ce4e7b1`  `experiments/logrca-product-freeze-20261209/CAL-rcaeval-root-system-TT-1307.json`
- `f6236ee6deb756886c00e50327fe5ecd80415ece67824b865b9c358b488180ce`  `experiments/logrca-base-dense-20261209/BASE-rcaeval-root-fault_type-cpu-1305.json`
- `dfc5d49b92a1f3aa597987a5f8d01ce60e5f59b3bc43ad8ab762eca3206c6a7a`  `experiments/logrca-base-dense-20261209/BASE-rcaeval-root-fault_type-cpu-1306.json`
- `11b3e404e917d472a1a788077c04cc7fc765d7af5e19ed0f4c0e8cd07ba99f22`  `experiments/logrca-base-dense-20261209/BASE-rcaeval-root-fault_type-cpu-1307.json`
- `f61fb9b829dab2d207bb511268fda55caabde8e1868b45b1f4e3b915d147f1a3`  `experiments/logrca-base-dense-20261209/BASE-rcaeval-root-fault_type-delay-1305.json`
- `fedb435c2088c1863fc9272a413e362c9354b5187e1a83540ca1ed8234cc041b`  `experiments/logrca-base-dense-20261209/BASE-rcaeval-root-fault_type-delay-1306.json`
- `ede697fab85d35aa421bcdcbe2ebe7de25643fdf458c0cda9f9ac301d74eb33d`  `experiments/logrca-base-dense-20261209/BASE-rcaeval-root-fault_type-delay-1307.json`
- `78881bee498564c7a9ef6b6cb45b39b2548853f6e70967fd9991ad97541062fb`  `experiments/logrca-base-dense-20261209/BASE-rcaeval-root-fault_type-disk-1305.json`
- `8ac8e956fcea9448d361d03b83c7b0e8645b57df8384689f905ef4917173341d`  `experiments/logrca-base-dense-20261209/BASE-rcaeval-root-fault_type-disk-1306.json`
- `d0572ad6f8f27ce25a83aacd0cdc7757e7adbd954f77982e4d1ec0b29549918f`  `experiments/logrca-base-dense-20261209/BASE-rcaeval-root-fault_type-disk-1307.json`
- `de3d7cae7fa41add7e5639f6338c586185d8933495158555e3f94ea8eb5ad572`  `experiments/logrca-base-dense-20261209/BASE-rcaeval-root-fault_type-f1-1305.json`
- `5cf101516bf4413b2f5f90faead3bcb638bed30249a626b9a77b99e568a8cf6c`  `experiments/logrca-base-dense-20261209/BASE-rcaeval-root-fault_type-f1-1306.json`
- `1f2297df20fdfbe32a6d8e944677bf64a736a46c12a0cc79bbac00142c8ed1d7`  `experiments/logrca-base-dense-20261209/BASE-rcaeval-root-fault_type-f1-1307.json`
- `947c4625cb9190b8451e3716c941db145656df0b5d40dfb9d3c9c1a01d05bc6e`  `experiments/logrca-base-dense-20261209/BASE-rcaeval-root-fault_type-f2-1305.json`
- `7851f8a5bcec216c1b48320e1468669853fefa9b616fd070e2cbea9afb8f2c2b`  `experiments/logrca-base-dense-20261209/BASE-rcaeval-root-fault_type-f2-1306.json`
- `3b576482ba8003ed376dad79b022459505ffd105b0b0c6f2380b6d7a103e48c3`  `experiments/logrca-base-dense-20261209/BASE-rcaeval-root-fault_type-f2-1307.json`
- `94fdd29649391c0edc462712ed8bba4c1be8a5d1b310cd16d7a89d1c34832dce`  `experiments/logrca-base-dense-20261209/BASE-rcaeval-root-fault_type-f3-1305.json`
- `abedc738696fde24972f340dfba1dd9ec4e07d6a1100ed51c5b1d75cf460d1e6`  `experiments/logrca-base-dense-20261209/BASE-rcaeval-root-fault_type-f3-1306.json`
- `cc34d578cbaa690fc016a58e7929f1942cfeb45df4920028f9fe09d42d47a890`  `experiments/logrca-base-dense-20261209/BASE-rcaeval-root-fault_type-f3-1307.json`
- `3c19b764f61e8d922a38e4b6973685fadbff250b99f9e0de313e0f3b2cb7c830`  `experiments/logrca-base-dense-20261209/BASE-rcaeval-root-fault_type-f4-1305.json`
- `f649cf530d5639d5b765b68a65cfadcd3b67ee8b7e95b462789a56f3744e5a63`  `experiments/logrca-base-dense-20261209/BASE-rcaeval-root-fault_type-f4-1306.json`
- `d2bd5d060cd3c8c1b415667dc6693637dcbe921157aa26e1e4fea93f283ba650`  `experiments/logrca-base-dense-20261209/BASE-rcaeval-root-fault_type-f4-1307.json`
- `efc63d1608d8e69952d0c6f2cf3f62ff816a92918ff1b70e3c11caf0f177ee38`  `experiments/logrca-base-dense-20261209/BASE-rcaeval-root-fault_type-f5-1305.json`
- `da7851dcde36fc2fb88b9d0470ed6dc7a57508ec15897057a09e24f371d17cf0`  `experiments/logrca-base-dense-20261209/BASE-rcaeval-root-fault_type-f5-1306.json`
- `3fc6f5a7e71adb582081dc86dc2980d0597942b266a248659f5cafbd5d7e01ae`  `experiments/logrca-base-dense-20261209/BASE-rcaeval-root-fault_type-f5-1307.json`
- `dc6e24d0780971610e864b38356d33be1b66242fbde77f81a695ef25bc958d4a`  `experiments/logrca-base-dense-20261209/BASE-rcaeval-root-fault_type-loss-1305.json`
- `0332addd2d8a3929d96cb0b21d4b92ebe8cddc6e283c19cc160743d9c91366ca`  `experiments/logrca-base-dense-20261209/BASE-rcaeval-root-fault_type-loss-1306.json`
- `26ad246778d639c6c856d326afac9690c60ef19a55fcb95db0061be5e484c9e3`  `experiments/logrca-base-dense-20261209/BASE-rcaeval-root-fault_type-loss-1307.json`
- `336d5e08f489f1efed7b83e7f881347f810622cee23381ee7e14baea73c282c8`  `experiments/logrca-base-dense-20261209/BASE-rcaeval-root-fault_type-mem-1305.json`
- `8a0f330214a27146f4ff48d4f4f48aee233bdcefb20acbecd18352cb8e7a2e55`  `experiments/logrca-base-dense-20261209/BASE-rcaeval-root-fault_type-mem-1306.json`
- `a5496c2b32c8f7852e30f47563d0c8c346e0797d4cacf243a54367eb97acdaa6`  `experiments/logrca-base-dense-20261209/BASE-rcaeval-root-fault_type-mem-1307.json`
- `b0d3a565f31027fcc65c57d0e6a349aeb1a6bd7550278ded3cca6455b6adb49e`  `experiments/logrca-base-dense-20261209/BASE-rcaeval-root-fault_type-socket-1305.json`
- `cbcf830acbd0b32ef1296515c8686644b7fde41975147636f5ba194a74c10e8c`  `experiments/logrca-base-dense-20261209/BASE-rcaeval-root-fault_type-socket-1306.json`
- `6b180cf0386f9ebc74eaa0dff8de6119146d39ef01112b2de9423f6924114bdf`  `experiments/logrca-base-dense-20261209/BASE-rcaeval-root-fault_type-socket-1307.json`
- `7f069a3d4cb23066e8dfe15924e676807df1ffc2fe40a0858172208172189d5d`  `experiments/logrca-base-dense-20261209/BASE-rcaeval-root-system-OB-1305.json`
- `ec74d75f4cb51dd79af62186aef49f826b7e68e2cd301411c8c983bd47cdd422`  `experiments/logrca-base-dense-20261209/BASE-rcaeval-root-system-OB-1306.json`
- `a85313b0ca74325d4d7029cfc2cd7e11bcbbc36380ba1a43465f9b6df4eeae83`  `experiments/logrca-base-dense-20261209/BASE-rcaeval-root-system-OB-1307.json`
- `027f3964143b3456af984cf66d699230186943eb7012558dd6c59a4d369d8b04`  `experiments/logrca-base-dense-20261209/BASE-rcaeval-root-system-SS-1305.json`
- `444a1c931702401c8dc574c388b1b150b16fb34d08df8c15e0e89c0721e7c636`  `experiments/logrca-base-dense-20261209/BASE-rcaeval-root-system-SS-1306.json`
- `23c015937286cf19d9be22c3841c9c73c9b8345c5c2424974f790050b4d45482`  `experiments/logrca-base-dense-20261209/BASE-rcaeval-root-system-SS-1307.json`
- `5eb9f2b89fce06ce9a9300399b26af5121fbe54f4eb0274f19f41950f79ec670`  `experiments/logrca-base-dense-20261209/BASE-rcaeval-root-system-TT-1305.json`
- `885823ee82ec71057bb1f2e29d043e84085049bcd3b0bfa3e4ad727f267013d9`  `experiments/logrca-base-dense-20261209/BASE-rcaeval-root-system-TT-1306.json`
- `be91a1fac47fde759541b03d95658f6032f63a2733d186d5dd2babc53a8db4d5`  `experiments/logrca-base-dense-20261209/BASE-rcaeval-root-system-TT-1307.json`
- `002e8ed38a63e1f3141033c53226b5d62812afb04d65dbf6644b86156e590d66`  `experiments/logrca-fusion-dense-20261209/FUSION-rcaeval-root-fault_type-cpu-1305.json`
- `53995029423c3fa08bd9aafe6bb8382b9a4ab9520881bb25964fb95284e460a4`  `experiments/logrca-fusion-dense-20261209/FUSION-rcaeval-root-fault_type-cpu-1306.json`
- `c66cf7682ccda82f24c7deb4c5780c710f1b8106d46b9d154f311efa66b4ac5a`  `experiments/logrca-fusion-dense-20261209/FUSION-rcaeval-root-fault_type-cpu-1307.json`
- `530bb246e8530a71fa5fea27f854e1525418158e48d30bf367e7b45348ece81c`  `experiments/logrca-fusion-dense-20261209/FUSION-rcaeval-root-fault_type-delay-1305.json`
- `d14e9d06461437c10468b30f461f8fa4175ed4f77e34a8077bfea429f2c02ea6`  `experiments/logrca-fusion-dense-20261209/FUSION-rcaeval-root-fault_type-delay-1306.json`
- `2f76ae694a3831d20d41ff957572765a803bbcfe39c76cfacb77367d200ec4d5`  `experiments/logrca-fusion-dense-20261209/FUSION-rcaeval-root-fault_type-delay-1307.json`
- `1c77b6125724ce07d2241eb35abcedab8d94cc8a9a50ac9ea42a8b60b7a61b31`  `experiments/logrca-fusion-dense-20261209/FUSION-rcaeval-root-fault_type-disk-1305.json`
- `f9f6eff727833badcd59a548acd09bd0ccc748a107e60f3e7036749c152b1664`  `experiments/logrca-fusion-dense-20261209/FUSION-rcaeval-root-fault_type-disk-1306.json`
- `35f33ea9e7e97d3056d4d15c153f31244a07e02db56c31d3727a677dc189add5`  `experiments/logrca-fusion-dense-20261209/FUSION-rcaeval-root-fault_type-disk-1307.json`
- `f4223e17aca658f8b979dcbe81919e578fdad383c9b7c7e45355e131ba743bc0`  `experiments/logrca-fusion-dense-20261209/FUSION-rcaeval-root-fault_type-f1-1305.json`
- `60d8324f62a9239a64c609d0df6f5d5f53bdb428c902a1ac4e7765cd41c8d602`  `experiments/logrca-fusion-dense-20261209/FUSION-rcaeval-root-fault_type-f1-1306.json`
- `ff75e57ea8de9c8281e2bc51d20fa0ac04544c095db4de13704d5500c782bcaa`  `experiments/logrca-fusion-dense-20261209/FUSION-rcaeval-root-fault_type-f1-1307.json`
- `14a941ca2702575a6f5e9524b7e6f4f89197538a24097455e18cebfd853c4cf9`  `experiments/logrca-fusion-dense-20261209/FUSION-rcaeval-root-fault_type-f2-1305.json`
- `8d0cae561ab9a0c34c2d857fa1b5b76e26bdf6227a3da3df503fd0191241b1fb`  `experiments/logrca-fusion-dense-20261209/FUSION-rcaeval-root-fault_type-f2-1306.json`
- `bd1d60e5c88dcd15f6ccc4da518e7be08d49fa99eb9ddf564c3bc2d0414db1d2`  `experiments/logrca-fusion-dense-20261209/FUSION-rcaeval-root-fault_type-f2-1307.json`
- `321db15324c0459cc7c2480bb1e8135feb3900f9b9e3e889c79dc9c6900662e5`  `experiments/logrca-fusion-dense-20261209/FUSION-rcaeval-root-fault_type-f3-1305.json`
- `62666bb3e9bdeb19bebe35ab0f350de896c933d040145a1d4b0eacca6f9394aa`  `experiments/logrca-fusion-dense-20261209/FUSION-rcaeval-root-fault_type-f3-1306.json`
- `e4c32aee62b1fe01d6ddc93c4a623908248cf32330bec19a4842108fdaa4d487`  `experiments/logrca-fusion-dense-20261209/FUSION-rcaeval-root-fault_type-f3-1307.json`
- `eea00aa55402f4d01039fddc075ffed57b7a1e57f632c870fe5298bc10de287a`  `experiments/logrca-fusion-dense-20261209/FUSION-rcaeval-root-fault_type-f4-1305.json`
- `0208762783839f68fb99bbcaf2d9cced36df6ba019ba7fbe44dd68f07266bb6e`  `experiments/logrca-fusion-dense-20261209/FUSION-rcaeval-root-fault_type-f4-1306.json`
- `185e0b9002fd575da34f0e8e06f1525a11027017ce4a8133a17eb1e5522d5181`  `experiments/logrca-fusion-dense-20261209/FUSION-rcaeval-root-fault_type-f4-1307.json`
- `75e1df0a3dd69d7f026d6aec05a5d7b937e1726fe9580c3d32f4a6d1adc0253a`  `experiments/logrca-fusion-dense-20261209/FUSION-rcaeval-root-fault_type-f5-1305.json`
- `2593579c2b58382af422febacbd0511a02de5d96cc57834337204a049e984181`  `experiments/logrca-fusion-dense-20261209/FUSION-rcaeval-root-fault_type-f5-1306.json`
- `78cefc67b998f1d79000bc1f732d5a452d95857b718d47df567c2f4a152331d3`  `experiments/logrca-fusion-dense-20261209/FUSION-rcaeval-root-fault_type-f5-1307.json`
- `29181170de22b3a94fc80734b87ceea086b983e4dc5c47b0db76476d5d3fb6cf`  `experiments/logrca-fusion-dense-20261209/FUSION-rcaeval-root-fault_type-loss-1305.json`
- `53d291b4d05e9257a05fe0d35266b4ea90a37196a1a8eda1f074ed0840313205`  `experiments/logrca-fusion-dense-20261209/FUSION-rcaeval-root-fault_type-loss-1306.json`
- `da51d85fb319f122d3d32d934340aee47d78a631b34333ee65b5a1712547986c`  `experiments/logrca-fusion-dense-20261209/FUSION-rcaeval-root-fault_type-loss-1307.json`
- `1a1400c76c85ca37600a1aeae875a2c43620f391fac8e5f13ee3c60327f9d920`  `experiments/logrca-fusion-dense-20261209/FUSION-rcaeval-root-fault_type-mem-1305.json`
- `452e492262fae0c47c4021fc8f6765068fb4cdacd4a8022488bcfe08a01d2924`  `experiments/logrca-fusion-dense-20261209/FUSION-rcaeval-root-fault_type-mem-1306.json`
- `fab0390be4925872ae80a64ae32e9f3bad8b2f4b493606c44e91f2bc80ab3cdc`  `experiments/logrca-fusion-dense-20261209/FUSION-rcaeval-root-fault_type-mem-1307.json`
- `6d1c69a78519b9a13b567b90f663f06076df33ea33b3d671f1a58f0878003eac`  `experiments/logrca-fusion-dense-20261209/FUSION-rcaeval-root-fault_type-socket-1305.json`
- `1d10f542472dfb52c33b07314102e3a2d8540b559030100b50ceaa337258f57e`  `experiments/logrca-fusion-dense-20261209/FUSION-rcaeval-root-fault_type-socket-1306.json`
- `2492c18ecf5e760be0cc4187710d957aec597593d74ee7f06f033c1d522066bc`  `experiments/logrca-fusion-dense-20261209/FUSION-rcaeval-root-fault_type-socket-1307.json`
- `eb869c2b8a9767ee54c5170c4f5f39e4428fd714bee0a9bdb422ba4a7decd71f`  `experiments/logrca-fusion-dense-20261209/FUSION-rcaeval-root-system-OB-1305.json`
- `a4b61fce97088b8b4e42f1762832130b2aa205d61f7c15e4805e58bd235b4a94`  `experiments/logrca-fusion-dense-20261209/FUSION-rcaeval-root-system-OB-1306.json`
- `1dbf118242abe77608854af3afe0555d1b4ab64bba5805dfa30f7c91d164bfce`  `experiments/logrca-fusion-dense-20261209/FUSION-rcaeval-root-system-OB-1307.json`
- `357ca5234f8946e451af2c17a29ecf4eb5ce5c4cdb4549b66a9e7424ca68c414`  `experiments/logrca-fusion-dense-20261209/FUSION-rcaeval-root-system-SS-1305.json`
- `6f6662a7bee02d5a7793858d08e1fce8a8879e46499811623680b2e171d5401d`  `experiments/logrca-fusion-dense-20261209/FUSION-rcaeval-root-system-SS-1306.json`
- `d4c70ea1e7a3737996ed146ce06dc6acc47cd73942141052f4c98cc12d4ff1e0`  `experiments/logrca-fusion-dense-20261209/FUSION-rcaeval-root-system-SS-1307.json`
- `099cd9f973da2d615f0a1926d5de124eed33a34de10d92e5270bbdec78f6058e`  `experiments/logrca-fusion-dense-20261209/FUSION-rcaeval-root-system-TT-1305.json`
- `876d59766efe21ecc97874782dd3ea2f6335a6b21fb9c0e33089b1a20b5b294c`  `experiments/logrca-fusion-dense-20261209/FUSION-rcaeval-root-system-TT-1306.json`
- `48988511007f2dc15db7420251da744a8d669e06e72374916f2d07d9eeb405d7`  `experiments/logrca-fusion-dense-20261209/FUSION-rcaeval-root-system-TT-1307.json`
- `e4b618db3c118edba0dd83299dc07240bb609d596bee788a4c6070943b1f24bd`  `configs/playbook_vi.yaml`
