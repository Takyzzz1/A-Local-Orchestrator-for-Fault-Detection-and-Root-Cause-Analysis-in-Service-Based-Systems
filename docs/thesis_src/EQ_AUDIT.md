# Đối chiếu công thức với mã

Số cũ trỏ về bản thảo nhập từ ZIP. Một số công thức giải thích lý thuyết được giữ để hội đồng đọc, với trạng thái triển khai ghi riêng. Các số mới đi theo thứ tự xuất hiện trong chương.

| Số mới | Số cũ | Nguồn thực hiện hoặc đối chiếu | Kết quả rà |
|---|---|---|---|
| 1.1 | 1.1 | `scripts/gatv2_shared_encoder.py:43–52`, PyG `GATv2Conv.edge_update` | Hai phép chiếu nút gửi và nhận. LeakyReLU đứng trước tích với vector attention. Công thức minh họa bỏ thuộc tính cạnh; triển khai có ở 3.6. |
| 1.2 | 1.2 | `scripts/gatv2_shared_encoder.py:49–50`, PyG `GATv2Conv.edge_update` | Chuẩn hóa trên cạnh đi vào nút nhận, không thêm self-loop trong FULL. Một đầu chú ý. |
| 1.3 | 1.3 | `scripts/gatv2_shared_encoder.py:63–66`, PyG `GATv2Conv.message` | Bỏ hạng cộng W_R h_i khỏi phép tích chập. Thêm bias đầu ra, diễn giải residual riêng ở 3.7. |
| 1.4 | 1.4 | `scripts/gatv2_shared_encoder.py:52–67` | Thay AGG chung bằng concat trạng thái từng lớp rồi chiếu tuyến tính. |
| 1.5 | 1.5 | `02_ch1.txt`, tài liệu tham khảo [6]; `scripts/rw_features.py:39–87` là walk hiện hành | Công thức trọng số node2vec để so sánh lý thuyết. Walk của sản phẩm dùng cạnh theo hướng và token, không dùng p/q của công thức này. |
| 1.6 | 1.6 | `scripts/rw_features.py:119–130` | α là xác suất đi tiếp, e là phân phối trở về. Trường hợp nút cụt tách ra ở 3.5. |
| 1.7 | 1.7 | `scripts/rw_features.py:91–116` | Sửa A D⁻¹ thành D⁻¹ A theo chuẩn hóa hàng. |
| 1.8 | 1.8 | `02_ch1.txt`, tài liệu [16]; `experiments/logrca-fusion-dense-20261209/STEP3_SUMMARY.md` | Dạng lý thuyết cân bằng nhiệm vụ. P2 bị chặn ở hợp đồng dữ liệu nên không có mô hình P2 đã fit. |
| 1.9 | 1.9 | `scripts/run_rcaeval_phase_a_followup.py:185–192`; `scripts/evaluate_rcaeval_rw_features.py:248–252` | Giữ Hit@k và MRR; mô tả rõ mẫu số theo ca. |
| 1.10 | 1.10 | `scripts/run_rw_shared_encoder.py:120–136`; `scripts/evaluate_corpus_b_rw_features.py:68–77` | Giữ công thức Macro-F1 và AP, bổ sung định nghĩa mọi biến. AP của GNN-P được tổng hợp theo phạm vi chỉ định. |
| 3.1 | 3.1 | `scripts/prepare_rcaeval_temporal.py:199–248` | Giới hạn cutoff cho cạnh quan sát, ghi cạnh tài liệu có nguồn riêng. |
| 3.2 | 3.2 | `scripts/gnn_app_telemetry.py:18–27` | Giữ phép ghép giá trị với bit quan sát. |
| 3.3 | Mới | `scripts/prepare_rcaeval_temporal.py:104–119`; `scripts/gnn_app_telemetry.py:70–77` | Thêm robust z từ trung vị neo và MAD, cắt trần chỉ ở tensor. max_z riêng lấy điểm chưa cắt. |
| 3.4 | 3.3 | `scripts/rw_features.py:91–116` | Ghi đúng hai khối theo chiều gọi và hai chiều cùng trọng số. |
| 3.5 | 3.4 | `scripts/rw_features.py:91–130`; `scripts/evaluate_rcaeval_rw_features.py:49–61` | β đặt trọng số cạnh ngược; α là xác suất đi tiếp. Bổ sung phần xác suất của nút cụt trở về ứng viên c. |
| 3.6 | 3.5 | `scripts/gatv2_shared_encoder.py:18–50`, PyG `GATv2Conv.edge_update` | Dùng W_E r với r one-hot; W_L và W_R dùng chung qua các loại cạnh. |
| 3.7 | u_res | `scripts/gatv2_shared_encoder.py:63–67` | ELU trên thông điệp rồi cộng residual, sau cùng LayerNorm. |
| 3.8 | 3.6 | `scripts/gatv2_shared_encoder.py:31–46`, `:56–63` | Bỏ mô tả MLP cập nhật nút ảo riêng. Thay bằng cạnh hai chiều và token khởi tạo học được. |
| 3.9 | 3.7 | `scripts/gnn_app_models.py:67–78`; `scripts/run_prompt_b.py:227–255` | Giữ loss listwise trên ứng viên cùng sự cố. |
| 3.10 | Tách từ 3.8 | `scripts/run_prompt_b.py:184–214`; `scripts/run_prompt_c.py:339–345` | Tách công thức z-score và mẫu số an toàn. GNN1 theo fit, GNN2 theo ca, GNN-P theo ca và horizon. |
| 3.11 | 3.8 | `scripts/run_prompt_b.py:217–257` | Học hệ số không âm trên fit OOF bằng L-BFGS-B và phạt L2; không ép tổng bằng 1. |
| 3.12 | 3.9 | `scripts/run_prompt_b.py:110–127`, `:135–180` | ELU thay ReLU, 32 đơn vị ẩn và dropout 0,10; chuẩn hóa theo fit rồi chặn; loss theo nhiệm vụ. |
| 3.13 | Mới | `scripts/run_prompt_b2_gated.py:58–73` | Cổng G1 học một hệ số sigmoid dùng chung. |
| 3.14 | u_gate | `scripts/run_prompt_b2_gated.py:58–93`, `:145–196` | Cổng G2 từ meta, fit trọng số có phạt L2; cổng được đánh số. |
| 3.15 | Mới | `scripts/run_prompt_b2_gated.py:58–93`, `:149–153` | G3 softmax qua nguồn; chỉ GNN-P thêm max_z. |
| 3.16 | Mới | `scripts/run_prompt_c.py:121–134` | Softmax hoặc sigmoid sau chia T; fit theo NLL trên điểm OOF. |
| 3.17 | Mới | `scripts/run_prompt_c.py:136–144` | ECE top-label theo mười bin, trọng số theo cỡ bin. |
| 3.18 | 3.11 | `scripts/run_prompt_c.py:184–204`; `scripts/calibrate_prompt_c_impact_pairs.py:11–15` | Tối đa coverage đạt accuracy fit; gom confidence bằng nhau, không có ngưỡng hợp lệ thì abstain. |
| 4.1 | Mới | `scripts/replay_rcaeval_blind_dev.py:69–131`; `scripts/gnn_app_telemetry.py:72–73` | Lấy max robust z chưa cắt trần trên các nhóm và khung sớm quan sát được. |

Các ví dụ tính tay trong đề án dùng cùng đồ thị minh họa. Chúng không phải số đo RCAEval. PPR, GATv2, P1 và Dense đã được sửa ở tầng mô tả; checkpoint và số liệu khóa được giữ nguyên.
