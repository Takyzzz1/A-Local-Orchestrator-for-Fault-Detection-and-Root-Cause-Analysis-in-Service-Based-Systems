# PROMPT N — Dọn repo LogRCA và đẩy bản đã chốt lên GitHub

Repo: `C:\Users\12050\OneDrive\Desktop\LogRCA`. Mục tiêu: GitHub chỉ còn phần **đúng và đã chốt** để bảo vệ. File sai, lỗi thời hoặc rác bị gỡ khỏi git, nhưng **không mất gì**: mọi thứ cũ vẫn lấy lại được qua tag sao lưu.

## Bước 0 — An toàn trước khi dọn
1. Chạy `git status`, `git remote -v`, `git branch -a` và ghi kết quả vào báo cáo. Nếu chưa có remote GitHub thì **dừng** và báo lại, không tự tạo repo.
2. Commit toàn bộ thay đổi đang dở với message `wip: snapshot before cleanup`.
3. Tạo tag sao lưu `backup/pre-cleanup-2026-12-10` và đẩy riêng tag này lên remote **trước tiên**.
4. **Kiểm tra bí mật.** Chạy `git log --all --oneline -- .secrets` và quét lịch sử tìm chuỗi có dạng khóa hoặc token (`api_key`, `token`, `sk-`, `ghp_`, `password=`).
   - Nếu `.secrets/` hoặc khóa thật **từng được commit**: **dừng**, liệt kê commit và file liên quan, và ghi rằng khóa cần được thu hồi rồi tạo lại.
   - Không tự viết lại lịch sử.
5. Làm việc trên nhánh `cleanup/defense-release`.

## Bước 1 — Phân loại mọi file đang được git theo dõi
Tạo `CLEANUP_LIST.md`, xếp mỗi file hoặc thư mục đang tracked vào đúng một nhóm và ghi lý do một dòng.

**GIỮ (đã chốt)**
- `src/`, `tests/`, `configs/`, `scripts/` đang được dùng, `main.py`, `requirements.txt`, `pytest.ini`, `CITATION.cff`, `README.md`, `DECISIONS.md`.
- Workbench duy nhất: `web/logrca-v3/` (index.html, app.js, app.css, dkg3d.*, workbench-*.js) cùng `web/vendor/`.
- FREEZE v1:
  - manifest và SHA-256 `83105469ace4b8325c0bab8afb8393abc4b985440e68d042207c47a94529c2f5`;
  - checkpoint nếu ≤ 50 MB. Nếu lớn hơn thì dùng Git LFS; nếu repo chưa có LFS thì **không đẩy file**, chỉ ghi đường dẫn, kích thước và SHA-256 vào README.
- Tiền đăng ký (PREREG\*) kèm SHA-256, cùng các file tổng hợp kết quả: FINAL_RESULTS, E/G/G2/G3/H/K/K2/L/M_SUMMARY.
- Đề án: nguồn `docs/thesis_src/` (cả `img/` và `figs_3panel/`), **chỉ bản đề án mới nhất** (.docx và .pdf).
- Demo: `demo/checkout-incident/` và `demo/checkout-incident-full/`.
- Ảnh chụp `docs/workbench_screens/` và các file chẩn đoán `docs/k_debug/`.
- Các prompt trong `Claude outputs/`: chuyển sang `docs/prompts/` bằng `git mv`.

**GỠ KHỎI GIT nhưng giữ trên máy** (`git rm --cached`, rồi thêm vào `.gitignore`)
- `.venv/`, `.pytest_cache/`, `__pycache__/`, `*.pyc`, `.vscode/`.
- `.secrets/` (thêm vào `.gitignore` dù chưa từng commit).
- Dữ liệu gốc RCAEval và file sinh ra lớn trong `data/`, `runs/`, `artifacts/`, `results/` thô. Chỉ giữ lại các file tổng hợp nhỏ đã nêu ở nhóm GIỮ. Thêm `data/README.md` hướng dẫn tải RCAEval.
- `backups/`.
- File > 50 MB bất kỳ, trừ khi đã đưa vào LFS.

**XÓA KHỎI GIT** (`git rm`; bản cũ vẫn nằm trong tag sao lưu)
- Đề án bản cũ (v1–v6, các bản nháp) khi đã có bản mới nhất.
- Giao diện cũ đã được Workbench /v3/ thay thế: kiểm tra `frozen.html`, `frozen.js`, `frozen.css` và các trang demo đơn giản khác. **Chỉ xóa nếu** `src/logrca/api.py` và test không còn route hay import nào trỏ tới chúng. Nếu còn thì để GIỮ và ghi lý do.
- Mã và thí nghiệm của hướng cũ đã bỏ (huấn luyện tuần tự, walk ngắn), **chỉ khi** không được import ở đâu và không được đề án trích dẫn làm nguồn số liệu. Nếu được trích thì chuyển vào `archive/` thay vì xóa.
- `demo/checkout-incident/checkout-incident-v2.json` (nếu có), vì đã được `checkout-incident-full.json` thay thế.
- Script dọn đĩa và file tạm cá nhân như `cleanup_disk_logrca.ps1` và `*.tmp`.

**KHÔNG CHẮC**: liệt kê riêng và **không đụng tới**, để người dùng tự quyết.

## Bước 2 — Thực hiện
- Làm đúng theo `CLEANUP_LIST.md`. Không xóa file nào nằm ngoài danh sách.
- Cập nhật `.gitignore` và `README.md`:
  - cách chạy Workbench tại `127.0.0.1:8816/v3/`;
  - cách nạp file demo;
  - số test;
  - nhãn “development – kiểm định chéo” cho toàn bộ số liệu.
- Chạy toàn bộ test. **Phải pass hết** mới được commit. Nếu fail do vừa xóa nhầm thì khôi phục file đó và chuyển nó sang nhóm GIỮ.
- Kiểm tra lại: Workbench vẫn mở được, nạp `checkout-incident-full.json` vẫn ra payment-db là gốc.
- Commit với message: `chore: clean repo for defense release (keep FREEZE v1, Workbench v3, thesis latest)`.

## Bước 3 — Đẩy lên GitHub
- `git push -u origin cleanup/defense-release`.
- Nếu có `gh`: mở pull request vào nhánh mặc định, dán `CLEANUP_LIST.md` làm mô tả, rồi merge sau khi CI (nếu có) xanh. Nếu không có `gh`: merge vào nhánh mặc định bằng `--no-ff` rồi push.
- Tạo tag `defense-v1` trên commit cuối và push tag.
- **Không dùng `git push --force`** lên nhánh mặc định.

## Báo cáo: `N_SUMMARY.md`
- Kết quả kiểm tra bí mật.
- Số file đã giữ, gỡ và xóa.
- Dung lượng repo trước và sau (`git count-objects -vH`).
- Danh sách KHÔNG CHẮC.
- Số test pass.
- Link PR hoặc commit và tag trên GitHub.
- Cách lấy lại một file cũ: `git checkout backup/pre-cleanup-2026-12-10 -- <đường dẫn>`.
