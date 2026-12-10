# Dựng lại đề án LogRCA

Thư mục này chứa nguồn đã biên tập từ `Claude outputs/de_an_src.zip`. Sửa các tệp `.txt`, `eqs.py` và `figs.py`, sau đó chạy tại thư mục này. Các script `revise_prompt_f.py`, `finalize_markup.py` và `refine_narrative.py` ghi lại các lượt sửa nguồn nhập ban đầu và không cần chạy lại khi dựng bản hiện hành.

```powershell
npm.cmd install --no-audit --no-fund
python eqs.py
python figs.py
node --preserve-symlinks --preserve-symlinks-main build.js
python post.py
python check_numbers.py
```

`eqs.py` gọi Pandoc để tạo OMML. `post.py` kiểm tra số ô công thức và đánh số theo `equation_numbers.json`. Mục lục, danh mục bảng và danh mục hình giữ field của Word. Khi có Word desktop, mở `out.docx`, cập nhật field bằng F9 rồi xuất PDF. Bản PDF kèm lần này xuất cục bộ từ `out.docx` bằng LibreOffice. Dùng `python review_pdf.py out.pdf check` để render ảnh từng trang và ảnh đối chiếu theo nhóm.

Ảnh `wb_rcaeval_p1.png` và `wb_rcaeval_dense.png` lấy từ suy luận cục bộ trên hai fixture development. Có thể chụp lại bằng `capture_workbench.cjs` khi Workbench mở ở cổng 8816, máy có Chrome và đã cài `playwright-core`. Đường dẫn tệp kết quả để tái tạo hình định lượng nằm trong `figs.py` và `NUMBERS_CHECK.md`.
