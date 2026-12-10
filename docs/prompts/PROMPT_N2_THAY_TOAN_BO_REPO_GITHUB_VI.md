# PROMPT N2 — Thay toàn bộ repo GitHub bằng bản LogRCA đã chốt

**Thay thế Prompt N.** Người dùng xác nhận repo GitHub cũ sai nhiều và muốn **xóa hết rồi đẩy lại**:

`https://github.com/Takyzzz1/A-Local-Orchestrator-for-Fault-Detection-and-Root-Cause-Analysis-in-Service-Based-Systems.git`

Repo local: `C:\Users\12050\OneDrive\Desktop\LogRCA`

Cách làm: dựng lịch sử mới hoàn toàn (nhánh orphan), chỉ chứa bản đã chốt, rồi ghi đè `main` trên GitHub. Trước khi ghi đè phải sao lưu toàn bộ repo cũ **ra ngoài GitHub**.

## Bước 0 — Sao lưu repo GitHub cũ (bắt buộc, làm trước mọi thứ)
1. Clone bản sao đầy đủ ra **ngoài** thư mục OneDrive của dự án:
   `git clone --mirror <URL> C:\Users\12050\LogRCA_github_old_2026-12-10.git`
2. Nén thư mục đó thành `LogRCA_github_old_2026-12-10.zip`.
3. Kiểm tra bản sao bằng `git --git-dir=... log --all --oneline | wc -l` và `git --git-dir=... branch -a`, ghi kết quả vào báo cáo.
4. Liệt kê mọi nhánh và tag trên remote (`git ls-remote --heads --tags origin`). Ghi danh sách này vào `N2_SUMMARY.md`.
5. **Nếu sao lưu thất bại thì DỪNG.** Không ghi đè gì cả.

## Bước 1 — Chuẩn bị cây thư mục sạch trong repo local
1. Commit phần đang dở ở local: `wip: snapshot before clean release`. Tạo nhánh local `old-history` trỏ vào commit này. Nhánh này **không đẩy lên GitHub**.
2. Phân loại file theo **Bước 1 của Prompt N** (GIỮ / GỠ KHỎI GIT / XÓA KHỎI GIT / KHÔNG CHẮC) và ghi vào `CLEANUP_LIST.md`.
   - **Không xóa file nào khỏi ổ đĩa.** Chỉ quyết định file nào vào bản phát hành.
   - File KHÔNG CHẮC thì để ngoài bản phát hành và liệt kê cho người dùng.
3. Viết `.gitignore` đầy đủ: `.venv/`, `__pycache__/`, `*.pyc`, `.pytest_cache/`, `.vscode/`, `.secrets/`, `data/raw/`, `runs/`, `backups/`, `archive/`, `*.zip`, các file > 50 MB, đề án bản cũ, `Claude outputs/` (bản dùng là `docs/prompts/`).
4. Đưa các prompt trong `Claude outputs/` vào `docs/prompts/`.
5. Cập nhật `README.md` với các mục:
   - Tiêu đề tiếng Anh: *A Local Orchestrator for Fault Detection and Root Cause Analysis in Service-Based Systems*.
   - Tóm tắt T0–T4.
   - Cách cài đặt và chạy Workbench tại `127.0.0.1:8816/v3/`.
   - Cách nạp `demo/checkout-incident-full/checkout-incident-full.json`.
   - Bảng kết quả tốt nhất, ghi nhãn “development – kiểm định chéo”.
   - FREEZE v1 với SHA-256 `83105469ace4b8325c0bab8afb8393abc4b985440e68d042207c47a94529c2f5`.
   - Số test.
   - Giới hạn: chưa có tập kiểm tra niêm phong.
   - Hướng dẫn tải RCAEval, vì dữ liệu gốc không đưa lên repo.

## Bước 2 — Dựng lịch sử mới
```
git checkout --orphan release-clean
git rm -r --cached . -q
git add -A                      # chỉ những gì .gitignore cho phép
git status --short > release_files.txt
```
- Đối chiếu `release_files.txt` với nhóm GIỮ. Mọi file ngoài danh sách phải được giải thích hoặc gỡ ra.
- **Quét bí mật trên đúng tập file sắp commit.** Dùng `gitleaks detect --no-git` nếu có. Nếu không có thì grep các mẫu `api_key|token|secret|password|sk-|ghp_|AKIA|BEGIN .*PRIVATE KEY`. **Thấy khóa thật thì DỪNG và báo lại.**
- Kiểm tra không file nào > 50 MB (`git ls-files -s` kết hợp kích thước). Checkpoint lớn thì dùng Git LFS, hoặc chỉ ghi SHA-256 và đường dẫn vào README.
- Chạy toàn bộ test trên cây này. **Phải pass hết.** Kiểm tra Workbench vẫn mở được, và file demo vẫn ra payment-db.
- Commit một lần duy nhất: `LogRCA defense release v1 (FREEZE v1, Workbench v3, thesis latest)`.

## Bước 3 — Ghi đè GitHub
1. Kiểm tra `git remote -v` trỏ đúng URL ở trên. Nếu chưa đúng thì `git remote set-url origin <URL>`.
2. `git push --force origin release-clean:main`
3. Xóa mọi nhánh và tag cũ trên remote đã liệt kê ở Bước 0, **trừ `main`**:
   - nhánh: `git push origin --delete <tên-nhánh>`
   - tag: `git push origin --delete tag <tên-tag>`
   - **Không đẩy** nhánh `old-history` và tag sao lưu local lên GitHub.
4. Nếu có `gh`: `gh repo edit --default-branch main`. Cập nhật mô tả repo theo tiêu đề tiếng Anh.
5. Tạo tag `defense-v1` trên commit mới rồi push tag.
6. Ở local: đổi tên `release-clean` thành `main` (`git branch -M main`) và set upstream.

## Bước 4 — Kiểm chứng
- Clone mới từ GitHub vào một thư mục tạm, cài đặt, chạy test và mở Workbench.
- So sánh danh sách file trên GitHub với `release_files.txt`.
- `git ls-remote origin` chỉ còn `main` và `defense-v1`.

## Lưu ý cho người dùng (ghi vào báo cáo, không tự làm)
- Fork, pull request cũ và bản sao người khác đã clone vẫn có thể giữ commit cũ. Nếu cần xóa sạch tuyệt đối, người dùng phải tự **xóa repo trên trang GitHub rồi tạo lại cùng tên**, sau đó chạy lại Bước 3.
- Issue và PR cũ không bị xóa bằng push.

## Báo cáo: `N2_SUMMARY.md`
- Đường dẫn file sao lưu và số commit cũ đã sao lưu.
- Danh sách nhánh và tag cũ đã xóa.
- Số file trong bản phát hành.
- Kết quả quét bí mật.
- Số test pass.
- Dung lượng repo.
- Link commit và tag mới.
- Danh sách KHÔNG CHẮC.
- Cách khôi phục repo cũ nếu cần: `git clone C:\Users\12050\LogRCA_github_old_2026-12-10.git`.
