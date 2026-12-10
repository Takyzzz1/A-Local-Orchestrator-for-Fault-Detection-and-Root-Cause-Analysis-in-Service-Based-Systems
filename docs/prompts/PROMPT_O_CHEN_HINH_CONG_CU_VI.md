# PROMPT O — Chèn 6 hình ba khung mô tả từng công cụ vào đề án

Các hình đã có sẵn trong `docs/thesis_src/img/`. Script sinh hình nằm ở `docs/thesis_src/figs_3panel/tools.py`.

| File | Công cụ | Vị trí gợi ý trong đề án |
| --- | --- | --- |
| `fig_T0_vaitro_3khung.png` | T0, vai trò dịch vụ | Mục 4.7.2 “Vì sao T0 giữ bộ luật” |
| `fig_T1_phathien_3khung.png` | T1, phát hiện lỗi | Chương 3, phần mô tả công cụ T1 (mục 3.8) |
| `fig_T2_timgoc_3khung.png` | T2, tìm nguyên nhân gốc | Chương 3, phần T2 (mục 3.8) |
| `fig_TP_anhhuong_3khung.png` | TP, dự báo ảnh hưởng | Chương 3, phần TP, cạnh công thức 4.1 max_z |
| `fig_T4_dexuat_3khung.png` | T4, đề xuất xử lý | Mục 3.8.5 “Đề xuất xử lý sau chẩn đoán” |
| `fig_T3_diengiai_3khung.png` | T3, diễn giải bằng LLM | Mục 3.8.5, đoạn nói về T3 |

## Yêu cầu
1. Chèn mỗi hình đúng một lần, rộng bằng khổ chữ. Đặt sau đoạn văn đầu tiên nói về công cụ đó.
2. Mỗi hình có số hình theo chương và chú thích một dòng. Ngay trước hình là một đoạn 3–4 câu dẫn người đọc qua các khung A, B, C. Văn tự nhiên, không liệt kê máy móc.
3. Ghi trong chú thích hoặc đoạn dẫn rằng:
   - Khung A của T1, T2 và TP dùng **ca demo mô phỏng `checkout-incident`**, không phải dữ liệu RCAEval.
   - Khung A của T0 là **minh họa**.
   - Các số ở khung C là **development – kiểm định chéo**.
4. Đối chiếu từng con số trong khung C với bảng tương ứng của đề án: Bảng 4.13, 4.14, 4.15, 4.19 và mục Qwen. Nếu thấy lệch, **dừng và báo lại**, không tự sửa hình.
5. Cập nhật Danh mục hình và mọi tham chiếu chéo.
6. Xuất `.docx` và `.pdf`, rồi kiểm tra trên PDF xem hình có bị vỡ trang hoặc nhòe không.

## Báo cáo: `O_SUMMARY.md`
Ghi số hình mới, trang đặt hình, và kết quả đối chiếu số liệu.
