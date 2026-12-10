from sty import *

f, ax = fig(12, 5.0)
H = 500
# ---------- A: hai trục ----------
panel(ax, 10, 12, 376, H - 24, "A", "Hai trục kiểm định chéo trên RCAEval", "mỗi ô là nhóm ca theo hệ thống × loại lỗi")
def grid(x0, y0, mode, title, sub):
    s = 22
    note(ax, x0 + 5.5 * s, y0 + 50, title, c=INK, fs=8.5, bold=True)
    note(ax, x0 + 5.5 * s, y0 + 32, sub, fs=7.2)
    for r, sysn in enumerate(["OB", "SS", "TT"]):
        note(ax, x0 - 10, y0 - r * s - s / 2 + 4, sysn, fs=7, ha="right")
        for c in range(11):
            held = (mode == "fault" and c == 4) or (mode == "sys" and r == 1)
            ax.add_patch(FancyBboxPatch((x0 + c * s, y0 - (r + 1) * s + 4), s - 4, s - 4, boxstyle="round,pad=0,rounding_size=3",
                                        fc=(ORANGE if held else TEAL_L), ec=(ORANGE if held else TEAL), lw=0.8))
grid(60, 366, "fault", "Giữ riêng loại lỗi", "11 fold · 466 ca duy nhất · “gặp loại lỗi mới”")
grid(60, 206, "sys", "Giữ riêng hệ thống", "3 fold · 221 ca duy nhất · “gặp hệ thống mới”")
ax.add_patch(FancyBboxPatch((60, 60), 16, 14, boxstyle="round,pad=0,rounding_size=2", fc=TEAL_L, ec=TEAL, lw=0.8)); note(ax, 82, 67, "huấn luyện (fit)", ha="left", fs=7.2)
ax.add_patch(FancyBboxPatch((200, 60), 16, 14, boxstyle="round,pad=0,rounding_size=2", fc=ORANGE, ec=ORANGE, lw=0.8)); note(ax, 222, 67, "chấm (val)", ha="left", fs=7.2)
note(ax, 198, 36, "3 seed: 1305 · 1306 · 1307", c=INK, fs=7.5, bold=True)
arrow(ax, 388, 250, 406, 250, c=INK, lw=1.6, ms=12)

# ---------- B: trong một fold ----------
X0 = 408
panel(ax, X0, 12, 376, H - 24, "B", "Trong mỗi fold: học trên fit, chấm trên val", "không tham số nào được chọn bằng dữ liệu chấm")
box(ax, X0 + 188, 402, 300, 40, "Phần fit", "huấn luyện GATv2 FULL, MLP, RF", fc=TEAL_L, ec=TEAL, lw=1.3, fs=9)
arrow(ax, X0 + 188, 382, X0 + 188, 368)
box(ax, X0 + 188, 348, 300, 40, "Logit out-of-fold bên trong", "dự đoán trên phần mô hình chưa thấy", fc="white", ec=LINE, fs=9)
for i, (t, sb) in enumerate([("w_m", "trọng số P1"), ("T", "nhiệt độ"), ("γ*", "ngưỡng ≥ 70%")]):
    cx = X0 + 88 + i * 100
    arrow(ax, X0 + 188, 328, cx, 300, c=LINE, lw=0.9, ms=7)
    box(ax, cx, 282, 86, 38, t, sb, fc=PURPLE_L, ec=PURPLE, fs=9.5, subfs=6.8)
    arrow(ax, cx, 263, X0 + 188, 232, c=LINE, lw=0.9, ms=7)
box(ax, X0 + 188, 214, 300, 36, "Khóa cấu hình · áp lên phần val", fc=GRAY_L, ec=LINE, fs=8.8)
arrow(ax, X0 + 188, 196, X0 + 188, 176)
box(ax, X0 + 188, 156, 300, 40, "Chỉ số trên val", "Hit@1 · AUC · AP · đúng / phủ", fc=ORANGE_L, ec=ORANGE, lw=1.3, fs=9)
arrow(ax, X0 + 188, 136, X0 + 188, 116)
box(ax, X0 + 188, 96, 300, 40, "So với mốc mạnh nhất", "CI 95% bootstrap ghép cặp · đối chứng bỏ / xáo cạnh", fc="white", ec=INK, fs=9, subfs=6.8)
note(ax, X0 + 188, 46, "đăng ký trước (PREREG) và khóa checkpoint bằng SHA-256", fs=7.2, style="italic")
arrow(ax, X0 + 378, 250, X0 + 396, 250, c=INK, lw=1.6, ms=12)

# ---------- C: kiểm toán holdout ----------
X1 = 806
panel(ax, X1, 12, 376, H - 24, "C", "Kiểm toán: “holdout” không độc lập", "đối chiếu định danh ca trước khi mở tập chấm")
ax.add_patch(Circle((X1 + 184, 300), 90, fc=TEAL_L, ec=TEAL, lw=2.0))
ax.add_patch(Circle((X1 + 192, 300), 90, fc="none", ec=ORANGE, lw=2.0, ls="--"))
note(ax, X1 + 100, 406, "tập refit: 735 ca", c=TEAL, fs=8, bold=True)
note(ax, X1 + 280, 406, "“holdout”: 735 ca", c=ORANGE, fs=8, bold=True)
note(ax, X1 + 188, 300, "735/735", c=INK, fs=14, bold=True)
note(ax, X1 + 188, 278, "ca trùng", c=INK, fs=8)
box(ax, X1 + 188, 160, 320, 54, "Quyết định", "bỏ bước mở holdout · mọi số ghi “development – kiểm định chéo”", fc="white", ec=INK, fs=9.5, subfs=7)
arrow(ax, X1 + 188, 206, X1 + 188, 188)
note(ax, X1 + 188, 104, "Nếu không kiểm toán, “kết quả holdout” sẽ đo trên chính", fs=7.3, c=MUTED)
note(ax, X1 + 188, 86, "dữ liệu đã huấn luyện và trông tốt hơn thực tế", fs=7.3, c=MUTED)
note(ax, X1 + 188, 46, "hướng phát triển: tập kiểm tra mới, niêm phong trước", fs=7.2, style="italic")
save(f, "fig_giaothuc_danhgia_3khung.png")
print("ok")
