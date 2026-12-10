# Phần 1 — Pretraining GATv2

Thăm dò trên RCAEval đã dùng. Chỉ masked reconstruction trên cửa sổ trước tiêm thuộc fit, không mở nhãn niêm phong.

| Trục | Cạnh thật MSE ± SD | Bỏ cạnh | Xáo giữ bậc | Cổng thấp hơn xáo |
|---|---:|---:|---:|---|
| P2 vai trò | 0.3280 ± 0.0281 | 0.3291 ± 0.0288 | 0.3278 ± 0.0280 | Không học được cấu trúc theo cổng |
| Giữ lại hệ thống | 0.2944 ± 0.0250 | 0.2961 ± 0.0242 | 0.2946 ± 0.0251 | Đạt |
| Giữ lại họ lỗi | 0.3288 ± 0.0286 | 0.3298 ± 0.0289 | 0.3288 ± 0.0286 | Đạt |

MSE và SD ở bảng trên gộp các lượt fold–seed. MSE từng fold, hệ thống, seed và mẫu số mask có trong CSV. Mỗi fold giữ một encoder cạnh thật chọn theo MSE trong fit.

[Đăng ký](PREREG_PRETRAIN.md) · [PRETRAIN_RESULTS.csv](PRETRAIN_RESULTS.csv) · [Hash checkpoint](PRETRAIN_MODELS.sha256)
