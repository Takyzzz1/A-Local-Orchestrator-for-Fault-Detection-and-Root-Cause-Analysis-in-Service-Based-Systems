from sty import *
import json, numpy as np
from matplotlib.patches import Rectangle

H = 500
PX = [10, 408, 806]
PW = 376


def vi(x, d=2):
    return f"{x:.{d}f}".replace(".", ",")


def frame(title_a, sub_a, title_b, sub_b, title_c, sub_c):
    f, ax = fig(12, 5.0)
    for (x, l, t, s) in zip(PX, "ABC", (title_a, title_b, title_c), (sub_a, sub_b, sub_c)):
        panel(ax, x, 12, PW, H - 24, l, t, s)
    for x in PX[:2]:
        arrow(ax, x + PW + 2, 250, x + PW + 20, 250, c=INK, lw=1.6, ms=12)
    return f, ax


def hbars(ax, x0, ytop, rows, vmax=1.0, width=170, label_w=110, step=34, fmt=lambda v: vi(v, 4), bh=13):
    """rows: (label, [values...], [colors...], bold). Values drawn as stacked thin bars per row."""
    for i, (lab, vals, cols, bold) in enumerate(rows):
        y = ytop - i * step
        note(ax, x0, y, lab, c=INK, fs=7.6, ha="left", bold=bold)
        for j, (v, c) in enumerate(zip(vals, cols)):
            yy = y + (len(vals) - 1) * (bh / 2 + 1) - j * (bh + 2)
            ax.add_patch(Rectangle((x0 + label_w, yy - bh / 2), width * v / vmax, bh, fc=c, ec="none"))
            note(ax, x0 + label_w + width * v / vmax + 5, yy, fmt(v), c=INK if bold else MUTED, fs=6.8, ha="left")


def legend(ax, x, y, items, fs=7.0, gap=95):
    for i, (c, t) in enumerate(items):
        ax.add_patch(Rectangle((x + i * gap, y - 5), 10, 10, fc=c, ec="none"))
        note(ax, x + i * gap + 14, y, t, c=INK, fs=fs, ha="left")


# =====================================================================================
# T0 · Nhận diện vai trò dịch vụ
# =====================================================================================
def t0():
    f, ax = frame("Đầu vào của T0", "thuộc tính tất định của từng dịch vụ (minh họa)",
                  "Bộ luật tất định", "khớp luật → vai trò; không khớp → từ chối",
                  "Vì sao giữ bộ luật", "giữ riêng hệ thống · 89 dịch vụ có nhãn")
    X = PX[0]
    rows = [("payment-db", "tên, cổng, metric đĩa", "cơ sở dữ liệu?"),
            ("cache-redis", "tên, lệnh GET/SET", "bộ nhớ đệm?"),
            ("message-broker", "publish/consume", "hàng đợi?"),
            ("api-gateway", "nhận từ frontend", "cổng vào?"),
            ("checkout-service", "không đủ tín hiệu", "?")]
    note(ax, X + 24, 404, "Dịch vụ", c=MUTED, fs=7.2, ha="left", bold=True)
    note(ax, X + 140, 404, "Trường nguồn", c=MUTED, fs=7.2, ha="left", bold=True)
    for i, (s, f_, g) in enumerate(rows):
        y = 372 - i * 52
        box(ax, X + 72, y, 110, 32, s, fc=BLUE_L if i < 4 else GRAY_L, ec=BLUE if i < 4 else LINE, fs=7.6)
        note(ax, X + 140, y + 7, f_, c=INK, fs=7.2, ha="left")
        note(ax, X + 140, y - 9, g, c=MUTED, fs=7.0, ha="left", style="italic")
    note(ax, X + 188, 60, "Chỉ dùng trường đáng tin; không đoán từ độ lệch metric", fs=7.2, style="italic")

    X = PX[1]
    box(ax, X + 188, 392, 230, 40, "Thuộc tính dịch vụ", "đọc từ snapshot trước t_c", fc="white", ec=INK, fs=8.5)
    arrow(ax, X + 188, 371, X + 188, 343)
    box(ax, X + 188, 318, 250, 46, "Luật 1 → Luật 2 → … → Luật n", "khớp đầu tiên quyết định vai trò", fc=PURPLE_L, ec=PURPLE, fs=8.5)
    arrow(ax, X + 150, 294, X + 98, 236)
    arrow(ax, X + 226, 294, X + 278, 236)
    box(ax, X + 92, 212, 140, 46, "Có vai trò", "độ tin cậy theo tầng luật", fc=GREEN_L, ec=GREEN, fs=8.5)
    box(ax, X + 284, 212, 140, 46, "Từ chối", "“chưa xác định vai trò”", fc=GRAY_L, ec=LINE, fs=8.5)
    arrow(ax, X + 284, 188, X + 284, 152, ls="--")
    box(ax, X + 284, 128, 150, 42, "GATv2 gợi ý", "chỉ hiển thị, không quyết", fc=BLUE_L, ec=BLUE, fs=8)
    note(ax, X + 188, 62, "Bảng tầng tin cậy khóa bằng mã băm SHA-256 (FREEZE v1)", fs=7.2, style="italic")

    X = PX[2]
    rows = [("Bộ luật", [1.0, 0.5843], [TEAL, ORANGE], True),
            ("Luật + GATv2", [0.9937, 0.5918], [TEAL, ORANGE], False)]
    legend(ax, X + 118, 412, [(TEAL, "đúng trên phần trả lời"), (ORANGE, "độ phủ")], gap=128)
    hbars(ax, X + 22, 372, rows, width=200, label_w=96, step=62, fmt=lambda v: vi(v * 100) + "%")
    ax.add_patch(FancyBboxPatch((X + 22, 118), 332, 128, boxstyle="round,pad=0,rounding_size=8", fc="white", ec=EDGE))
    note(ax, X + 38, 226, "Mô hình học tốt nhất (RF_STRICT)", c=INK, fs=7.8, ha="left", bold=True)
    ax.add_patch(Rectangle((X + 38, 188), 300, 16, fc=GRAY_L, ec="none"))
    ax.add_patch(Rectangle((X + 38, 188), 300 * 0.3296, 16, fc=RED, ec="none"))
    note(ax, X + 38 + 300 * 0.3296 + 6, 196, "Macro-F1 0,3296", c=INK, fs=7.4, ha="left")
    note(ax, X + 38, 160, "Thêm GATv2 chỉ tăng độ phủ 0,75 điểm %,", c=MUTED, fs=7.2, ha="left")
    note(ax, X + 38, 140, "trong khi độ đúng giảm → giữ bộ luật.", c=MUTED, fs=7.2, ha="left")
    note(ax, X + 188, 88, "Ưu tiên đúng hơn phủ: vai trò sai làm lệch cả T4", c=INK, fs=7.6, bold=True)
    note(ax, X + 188, 62, "số liệu development – kiểm định chéo", fs=7.0, style="italic")
    save(f, "fig_T0_vaitro_3khung.png")


# =====================================================================================
# T1 · Phát hiện lỗi
# =====================================================================================
def t1():
    f, ax = frame("Đầu vào: robust z theo khung 15 s", "ca demo checkout · nền −180…−60 s, trần 30",
                  "P1 → hiệu chỉnh → ngưỡng", "ba nguồn, T = 0,8834, γ* = 0,5013",
                  "Kết quả tốt nhất đạt được", "development – kiểm định chéo")
    M = np.load("t1_heat.npy"); svcs = json.load(open("t1_svcs.json"))
    X = PX[0]
    x0, y0, cw, rh = X + 128, 410, 28, 15.2
    from matplotlib import cm, colors
    cmap = colors.LinearSegmentedColormap.from_list("z", ["#F2F5F7", "#FCEBD6", ORANGE, RED])
    for i, s in enumerate(svcs):
        y = y0 - i * rh
        note(ax, x0 - 6, y, s, c=INK if s in ("payment-db", "payment-service") else MUTED, fs=6.0, ha="right",
             bold=s == "payment-db")
        for j in range(8):
            v = M[i, j]
            ax.add_patch(Rectangle((x0 + j * cw, y - rh / 2 + 0.8), cw - 2, rh - 1.6, fc=cmap(float(min(1.0, np.log1p(v) / np.log1p(30)))), ec="none"))
    line(ax, x0 + 4 * cw - 1, y0 + 10, x0 + 4 * cw - 1, y0 - 19.5 * rh, c=INK, lw=1.2, ls="--")
    note(ax, x0 + 2 * cw, y0 + 20, "bình thường", c=MUTED, fs=7)
    note(ax, x0 + 6 * cw, y0 + 20, "quan sát", c=MUTED, fs=7)
    for j, t in enumerate(["−60", "−45", "−30", "−15", "0", "15", "30", "45"]):
        note(ax, x0 + j * cw + cw / 2 - 1, y0 - 19.5 * rh - 10, t, c=MUTED, fs=5.8)
    note(ax, X + 188, 44, "Lỗi bắt đầu ở payment-db lúc 0 s, lan dần lên các dịch vụ gọi nó", fs=7.0, style="italic")

    X = PX[1]
    for i, (n, fc, ec) in enumerate([("GATv2 FULL", BLUE_L, BLUE), ("MLP", GRAY_L, LINE), ("RF_diagnostic", GRAY_L, LINE)]):
        box(ax, X + 70 + i * 118, 396, 104, 34, n, fc=fc, ec=ec, fs=8)
        arrow(ax, X + 70 + i * 118, 378, X + 188, 344)
    box(ax, X + 188, 322, 150, 40, "P1 = Σ w·z̃", "cộng logit đã chuẩn hóa", fc=TEAL_L, ec=TEAL, fs=8.5)
    arrow(ax, X + 188, 301, X + 188, 276)
    box(ax, X + 188, 256, 150, 36, "p = σ(s / T)", fc="white", ec=INK, fs=8.5)
    arrow(ax, X + 188, 237, X + 188, 212)
    box(ax, X + 188, 192, 180, 36, "Tin cậy của ca ≥ γ* ?", fc=PURPLE_L, ec=PURPLE, fs=8.5)
    arrow(ax, X + 150, 174, X + 104, 140); arrow(ax, X + 226, 174, X + 272, 140)
    box(ax, X + 98, 118, 160, 40, "Trả nhãn hai cửa sổ", "ca demo: tin cậy 84,2%", fc=RED_L, ec=RED, fs=8.5)
    box(ax, X + 278, 118, 130, 40, "Từ chối", fc=GRAY_L, ec=LINE, fs=8.5)
    note(ax, X + 188, 58, "Chấm theo ca: phải đúng cả cửa sổ bình thường lẫn quan sát", fs=7.0, style="italic")

    X = PX[2]
    rows = [("Giữ riêng loại lỗi", [0.7978, 0.9983], [TEAL, ORANGE], True),
            ("Giữ riêng hệ thống", [0.8588, 1.0], [TEAL, ORANGE], True)]
    legend(ax, X + 140, 412, [(TEAL, "đúng trên phần trả lời"), (ORANGE, "độ phủ")], gap=128)
    hbars(ax, X + 22, 372, rows, width=170, label_w=118, step=60, fmt=lambda v: vi(v * 100) + "%")
    note(ax, X + 22, 282, "AUC của P1", c=INK, fs=8, ha="left", bold=True)
    for i, (lab, v) in enumerate([("loại lỗi", 0.9594), ("hệ thống", 0.9815)]):
        y = 250 - i * 34
        note(ax, X + 22, y, lab, c=MUTED, fs=7.4, ha="left")
        ax.add_patch(Rectangle((X + 140, y - 7), 170, 14, fc=GRAY_L, ec="none"))
        ax.add_patch(Rectangle((X + 140, y - 7), 170 * v, 14, fc=BLUE, ec="none"))
        note(ax, X + 140 + 170 * v + 5, y, vi(v, 4), c=INK, fs=7, ha="left")
    note(ax, X + 188, 150, "Ứng viên gần nhất (AUC trung bình hai trục):", c=INK, fs=7.4)
    note(ax, X + 188, 128, "P1 0,9705 · P3-Dense 0,9700 · GATv2 FULL 0,9685", c=MUTED, fs=7.2)
    note(ax, X + 188, 74, "P1 thắng sát nút; được chọn vì truy được trọng số từng nguồn", c=INK, fs=7.2, bold=True)
    save(f, "fig_T1_phathien_3khung.png")


# =====================================================================================
# T2 · Tìm nguyên nhân gốc
# =====================================================================================
def t2():
    f, ax = frame("Ứng viên trên DKG", "ca demo checkout · màu = mức lệch, mũi tên = chiều gọi",
                  "Xếp hạng và từ chối", "P1 trên ứng viên, T = 1,0193, γ* = 0,1751",
                  "Kết quả tốt nhất đạt được", "Hit@1 · giữ riêng loại lỗi / giữ riêng hệ thống")
    X = PX[0]
    chain = [("frontend", 38), ("api-gateway", 30), ("checkout-service", 18), ("payment-service", 8), ("payment-db", 0)]
    for i, (s, on) in enumerate(chain):
        y = 400 - i * 66
        hot = s == "payment-db"
        box(ax, X + 120, y, 150, 34, s, f"lệch từ +{on} s", fc=RED_L if hot else ORANGE_L, ec=RED if hot else ORANGE, fs=8, lw=1.8 if hot else 1)
        if i < 4: arrow(ax, X + 120, y - 17, X + 120, y - 49)
    side = [("auth-service", 340), ("cart-service", 270), ("inventory-service", 200), ("order-service", 130)]
    for s, y in side:
        box(ax, X + 292, y, 120, 28, s, fc="white", ec=EDGE, fs=7.2, bold=False)
    note(ax, X + 292, 392, "không lệch", c=MUTED, fs=7, style="italic")
    note(ax, X + 188, 60, "Đặc trưng walk (PPR, RWPE) cho biết vị trí của từng nút trên đường gọi", fs=7.0, style="italic")
    note(ax, X + 188, 40, "Mốc mô phỏng: triệu chứng tới frontend ở +38 s", fs=7.0, style="italic")

    X = PX[1]
    box(ax, X + 188, 396, 250, 40, "P1 chấm mọi dịch vụ", "GATv2 FULL · MLP · RF_full", fc=TEAL_L, ec=TEAL, fs=8.5)
    arrow(ax, X + 188, 375, X + 188, 350)
    box(ax, X + 188, 330, 250, 36, "softmax(s / T) trên các ứng viên", fc="white", ec=INK, fs=8.3)
    arrow(ax, X + 188, 311, X + 188, 288)
    ax.add_patch(Rectangle((X + 40, 250), 296, 22, fc=GRAY_L, ec="none"))
    ax.add_patch(Rectangle((X + 40, 250), 296 * 0.564, 22, fc=RED, ec="none"))
    note(ax, X + 46, 261, "payment-db 56,4%", c="white", fs=7.8, ha="left", bold=True)
    note(ax, X + 40 + 296 * 0.564 + 6, 261, "19 dịch vụ còn lại 43,6%", c=MUTED, fs=7, ha="left")
    gx = X + 40 + 296 * 0.1751
    line(ax, gx, 240, gx, 282, c=PURPLE, lw=1.6)
    note(ax, gx, 230, "γ* = 17,51%", c=PURPLE, fs=7.2, bold=True)
    box(ax, X + 98, 160, 136, 46, "Top-1 ≥ γ*", "trả lời: gốc là payment-db", fc=RED_L, ec=RED, fs=8.3)
    box(ax, X + 278, 160, 136, 46, "Top-1 < γ*", "“chưa chắc” + top-3", fc=GRAY_L, ec=LINE, fs=8.3)
    note(ax, X + 188, 82, "Từ chối không đoán bừa: đưa ba ứng viên và bước kiểm tra an toàn", fs=7.0, style="italic")

    X = PX[2]
    rows = [("GATv2 cũ", [0.7457, 0.7524], [LINE, "#C5CED4"], False),
            ("MLP", [0.8099, 0.8331], [LINE, "#C5CED4"], False),
            ("P3-Dense", [0.8231, 0.8549], [LINE, "#C5CED4"], False),
            ("RF_full", [0.8316, 0.8676], [LINE, "#C5CED4"], False),
            ("GATv2 FULL", [0.8412, 0.8621], [BLUE, BLUE_L], False),
            ("P1", [0.8607, 0.8814], [TEAL, TEAL_L], True)]
    hbars(ax, X + 22, 404, rows, vmax=1.0, width=190, label_w=84, step=42, bh=12)
    note(ax, X + 188, 128, "P1 − RF_full: +0,0291 [0,0154; 0,0440] và +0,0138 [0,0065; 0,0248]", c=INK, fs=6.9)
    note(ax, X + 188, 96, "Sản phẩm: đúng 86,30% / 88,31%, phủ 99,83% / 99,55%", c=INK, fs=7.4, bold=True)
    note(ax, X + 188, 62, "vạch đậm: giữ riêng loại lỗi · vạch nhạt: giữ riêng hệ thống", fs=6.8, style="italic")
    save(f, "fig_T2_timgoc_3khung.png")


# =====================================================================================
# TP · Dự báo ảnh hưởng
# =====================================================================================
def tp():
    f, ax = frame("max_z sớm theo từng dịch vụ", "ca demo checkout · thời điểm bắt đầu lệch (z > 5)",
                  "Từ max_z tới dự báo", "theo cặp dịch vụ–horizon · T = 0,8767, ngưỡng 0,5",
                  "Đánh đổi đúng và phủ", "development – kiểm định chéo")
    X = PX[0]
    chain = [("payment-db", 0), ("payment-service", 8), ("checkout-service", 18), ("api-gateway", 30), ("frontend", 38)]
    x0, x1 = X + 130, X + 350
    line(ax, x0, 120, x1, 120, c=INK, lw=1)
    for t in (0, 10, 20, 30, 40):
        xx = x0 + (x1 - x0) * t / 40
        line(ax, xx, 116, xx, 124, c=INK, lw=1)
        note(ax, xx, 104, f"{t} s", c=MUTED, fs=6.8)
    for i, (s, on) in enumerate(chain):
        y = 390 - i * 56
        xx = x0 + (x1 - x0) * on / 40
        note(ax, x0 - 8, y, s, c=INK, fs=7.4, ha="right", bold=i == 0)
        line(ax, x0, y, x1, y, c=GRAY_L, lw=6)
        line(ax, xx, y, x1, y, c=RED if i == 0 else ORANGE, lw=6)
        note(ax, xx, y + 14, f"+{on} s", c=INK, fs=6.8)
    note(ax, X + 188, 62, "Lỗi lan ngược chiều gọi: từ cơ sở dữ liệu lên tới frontend", fs=7.0, style="italic")
    note(ax, X + 188, 42, "Dịch vụ đã lệch sớm được tách nhóm, không tính là “dự báo”", fs=7.0, style="italic")

    X = PX[1]
    note(ax, X + 188, 398, r"$\mathrm{max\_z}(v)=\max_{m,\,\tau}\ |z_{v,m,\tau}|$", c=INK, fs=10.5)
    note(ax, X + 188, 370, "m: metric · τ: khung trong cửa sổ sớm (công thức 4.1)", c=MUTED, fs=7)
    box(ax, X + 188, 326, 220, 32, "Cặp (dịch vụ, horizon)", fc="white", ec=INK, fs=8.3)
    arrow(ax, X + 188, 312, X + 188, 288)
    box(ax, X + 188, 268, 220, 36, "p = σ((max_z − 1) / T)", fc=TEAL_L, ec=TEAL, fs=8.5)
    arrow(ax, X + 188, 250, X + 188, 226)
    box(ax, X + 188, 206, 160, 36, "p ≥ 0,5 ?", fc=PURPLE_L, ec=PURPLE, fs=8.5)
    arrow(ax, X + 150, 188, X + 104, 156); arrow(ax, X + 226, 188, X + 272, 156)
    box(ax, X + 98, 134, 136, 40, "Bị ảnh hưởng", "cần theo dõi", fc=ORANGE_L, ec=ORANGE, fs=8.3)
    box(ax, X + 278, 134, 136, 40, "Không / từ chối", fc=GRAY_L, ec=LINE, fs=8.3)
    note(ax, X + 188, 62, "Hiệu chỉnh trên 813 cặp từ 159 ca · AP 0,9565", fs=7.2, style="italic")

    X = PX[2]
    ox, oy, w, h = X + 70, 110, 260, 250
    ax.add_patch(Rectangle((ox, oy), w, h, fc="white", ec=EDGE))
    for t in (0.4, 0.6, 0.8, 1.0):
        xx = ox + w * (t - 0.4) / 0.6
        line(ax, xx, oy, xx, oy + h, c=GRAY_L, lw=0.8)
        note(ax, xx, oy - 12, vi(t * 100, 0) + "%", c=MUTED, fs=6.6)
    for t in (0.75, 0.80, 0.85, 0.90):
        yy = oy + h * (t - 0.74) / 0.16
        line(ax, ox, yy, ox + w, yy, c=GRAY_L, lw=0.8)
        note(ax, ox - 6, yy, vi(t * 100, 0) + "%", c=MUTED, fs=6.6, ha="right")
    note(ax, ox + w / 2, oy - 30, "độ phủ", c=INK, fs=7.2)
    ax.text(ox - 40, oy + h / 2, "độ đúng", rotation=90, ha="center", va="center", fontsize=7.2, color=INK)
    pts = [("max_z · loại lỗi", 1.0, 0.7790, TEAL), ("max_z · hệ thống", 0.8673, 0.7993, TEAL),
           ("E1-GATv2 · loại lỗi", 0.5182, 0.8660, BLUE), ("E1-GATv2 · hệ thống", 0.4710, 0.8727, BLUE)]
    for lab, cov, acc, c in pts:
        px, py = ox + w * (cov - 0.4) / 0.6, oy + h * (acc - 0.74) / 0.16
        node(ax, px, py, r=7, fc=c, ec="white", lw=1)
        off = {"max_z · loại lỗi": (-10, 16, "right"), "max_z · hệ thống": (-10, 16, "right"),
               "E1-GATv2 · loại lỗi": (10, -16, "left"), "E1-GATv2 · hệ thống": (10, 16, "left")}[lab]
        note(ax, px + off[0], py + off[1], lab, c=INK, fs=6.6, ha=off[2])
    note(ax, X + 188, 54, "Giữ max_z: phủ rộng, dễ giải thích · GATv2 đúng hơn nhưng phủ ~½", fs=6.8, style="italic")
    save(f, "fig_TP_anhhuong_3khung.png")


# =====================================================================================
# T4 · Đề xuất xử lý
# =====================================================================================
def t4():
    f, ax = frame("Đầu vào của T4", "lấy từ dịch vụ T2 xếp đầu",
                  "Chọn mức đề xuất", "họ lỗi bằng LR, playbook làm khung an toàn",
                  "Đúng khi bắt buộc và khi chọn lọc", "LR · development – kiểm định chéo")
    X = PX[0]
    items = [("Gốc từ T2", "payment-db · 56,4%"), ("Metric lệch nhất", "error_percent, disk_wait_ms, latency_ms"),
             ("Thời điểm bắt đầu lệch", "+0 s, trước các dịch vụ khác"), ("Thống kê log", "số dòng lỗi, cảnh báo"),
             ("Tín hiệu láng giềng", "dịch vụ gọi tới đã lệch theo")]
    for i, (a, b) in enumerate(items):
        y = 392 - i * 62
        ax.add_patch(FancyBboxPatch((X + 24, y - 24), 328, 48, boxstyle="round,pad=0,rounding_size=8", fc="white", ec=EDGE))
        note(ax, X + 40, y + 8, a, c=INK, fs=8, ha="left", bold=True)
        note(ax, X + 40, y - 10, b, c=MUTED, fs=7.2, ha="left")
    note(ax, X + 188, 54, "Tất cả là đầu ra đã có, T4 không tự đo thêm", fs=7.0, style="italic")

    X = PX[1]
    box(ax, X + 188, 400, 210, 38, "T2 có trả lời không?", fc="white", ec=INK, fs=8.5)
    arrow(ax, X + 140, 381, X + 90, 344); arrow(ax, X + 236, 381, X + 286, 344)
    note(ax, X + 100, 372, "không", c=MUTED, fs=7)
    note(ax, X + 276, 372, "có", c=MUTED, fs=7)
    box(ax, X + 86, 318, 140, 46, "Thu thêm bằng chứng", "playbook chung", fc=GRAY_L, ec=LINE, fs=8)
    box(ax, X + 286, 318, 140, 46, "LR dự đoán họ lỗi", "xác suất theo họ", fc=BLUE_L, ec=BLUE, fs=8)
    arrow(ax, X + 286, 295, X + 286, 262)
    box(ax, X + 286, 240, 140, 38, "≥ ngưỡng đã lưu ?", fc=PURPLE_L, ec=PURPLE, fs=8)
    arrow(ax, X + 250, 221, X + 130, 182); arrow(ax, X + 300, 221, X + 290, 182)
    note(ax, X + 176, 212, "có", c=MUTED, fs=7); note(ax, X + 310, 200, "không", c=MUTED, fs=7, ha="left")
    box(ax, X + 110, 152, 180, 52, "Chắc chắn cao", "kiểm tra + hành động theo họ", fc=GREEN_L, ec=GREEN, fs=8, subfs=6.8)
    box(ax, X + 290, 152, 160, 52, "Dưới ngưỡng", "hành động chung + xác nhận", fc=ORANGE_L, ec=ORANGE, fs=8, subfs=6.8)
    ax.add_patch(FancyBboxPatch((X + 30, 40), 316, 40, boxstyle="round,pad=0,rounding_size=8", fc=INK, ec="none"))
    note(ax, X + 188, 60, "Người vận hành xác nhận và quyết định · ứng dụng chỉ đọc", c="white", fs=7.6, bold=True)

    X = PX[2]
    for k, (axis, forced, sel, cov) in enumerate([("Giữ riêng loại lỗi", 0.7437, 0.9856, 0.1172),
                                                    ("Giữ riêng hệ thống", 0.8282, 0.9726, 0.0825)]):
        y = 392 - k * 150
        note(ax, X + 22, y, axis, c=INK, fs=8, ha="left", bold=True)
        for j, (lab, v, c) in enumerate([("bắt buộc (phủ 100%)", forced, BLUE), ("chọn lọc: đúng", sel, TEAL), ("chọn lọc: phủ", cov, ORANGE)]):
            yy = y - 28 - j * 30
            note(ax, X + 22, yy, lab, c=MUTED, fs=7.0, ha="left")
            ax.add_patch(Rectangle((X + 140, yy - 7), 170, 14, fc=GRAY_L, ec="none"))
            ax.add_patch(Rectangle((X + 140, yy - 7), 170 * v, 14, fc=c, ec="none"))
            note(ax, X + 140 + 170 * v + 5, yy, vi(v * 100) + "%", c=INK, fs=7, ha="left")
    note(ax, X + 188, 72, "Luật cũ chỉ đúng 27,28% / 36,72% khi bắt buộc", c=INK, fs=7.2)
    note(ax, X + 188, 48, "Khi chắc thì gần như luôn đúng, nhưng ít khi chắc → mức gợi ý có kiểm soát", fs=6.8, style="italic")
    save(f, "fig_T4_dexuat_3khung.png")


# =====================================================================================
# T3 · Diễn giải bằng LLM cục bộ
# =====================================================================================
def t3():
    f, ax = frame("Đầu vào: bản đề xuất JSON", "đầu ra có cấu trúc của T1, T2, TP, T4 (rút gọn)",
                  "Sinh câu và kiểm tra", "Qwen2.5-3B qua llama.cpp, chạy CPU",
                  "Đo trên 150 ca development", "tỷ lệ kèm CI Wilson 95%")
    X = PX[0]
    js = ['{', '  "incident": true, "confidence": 0.842,', '  "root": "payment-db", "conf": 0.564,',
          '  "metrics": ["error_percent",', '              "disk_wait_ms"],', '  "onset_s": 0,',
          '  "actions": ["đối chiếu thay đổi',
          '               gần nhất", ...]', '}']
    ax.add_patch(FancyBboxPatch((X + 24, 118), 328, 300, boxstyle="round,pad=0,rounding_size=8", fc="#1F2A33", ec="none"))
    for i, s in enumerate(js):
        ax.text(X + 40, 396 - i * 30, s, fontsize=7.4, color="#D6F0EC", family="monospace", va="center")
    note(ax, X + 188, 80, "LLM chỉ được nói lại những gì có trong JSON này", c=INK, fs=7.4, bold=True)
    note(ax, X + 188, 56, "Không tự chẩn đoán, không tự đề xuất", fs=7.0, style="italic")

    X = PX[1]
    box(ax, X + 188, 400, 220, 38, "Qwen2.5-3B sinh câu", fc=BLUE_L, ec=BLUE, fs=8.5)
    arrow(ax, X + 188, 381, X + 188, 352)
    box(ax, X + 188, 322, 280, 52, "Bộ kiểm tra từng câu", "tên, số, hành động phải có nguyên văn trong JSON", fc=PURPLE_L, ec=PURPLE, fs=8.5, subfs=6.8)
    arrow(ax, X + 140, 296, X + 96, 254); arrow(ax, X + 236, 296, X + 280, 254)
    box(ax, X + 92, 228, 140, 46, "Đạt", "hiển thị cho người đọc", fc=GREEN_L, ec=GREEN, fs=8.3)
    box(ax, X + 284, 228, 140, 46, "Trượt / lỗi", "dùng mẫu cố định", fc=ORANGE_L, ec=ORANGE, fs=8.3)
    box(ax, X + 284, 140, 140, 46, "T2 từ chối", "luôn dùng mẫu cố định", fc=GRAY_L, ec=LINE, fs=8.3)
    arrow(ax, X + 284, 163, X + 284, 205, ls="--")
    note(ax, X + 188, 62, "Ở mức thăm dò: chưa phải thành phần đã đánh giá đầy đủ", fs=7.0, style="italic")

    X = PX[2]
    rows = [("Vi phạm nội dung", "1/146", 0.0068, 0.0012, 0.0378, RED),
            ("Lỗi runtime", "4/150", 0.0267, 0.0104, 0.0666, ORANGE),
            ("Rơi về mẫu cố định", "5/150", 0.0333, 0.0143, 0.0757, LINE)]
    ox, w = X + 150, 190
    for t in (0, 0.02, 0.04, 0.06, 0.08):
        xx = ox + w * t / 0.08
        line(ax, xx, 160, xx, 390, c=GRAY_L, lw=0.8)
        note(ax, xx, 148, vi(t * 100, 0) + "%", c=MUTED, fs=6.6)
    for i, (lab, frac, p, lo, hi, c) in enumerate(rows):
        y = 360 - i * 80
        note(ax, X + 22, y + 8, lab, c=INK, fs=7.8, ha="left", bold=True)
        note(ax, X + 22, y - 10, f"{frac} = {vi(p * 100)}%", c=MUTED, fs=7.2, ha="left")
        line(ax, ox + w * lo / 0.08, y, ox + w * hi / 0.08, y, c=c, lw=2)
        for e in (lo, hi):
            line(ax, ox + w * e / 0.08, y - 6, ox + w * e / 0.08, y + 6, c=c, lw=2)
        node(ax, ox + w * p / 0.08, y, r=6, fc=c, ec="white", lw=1)
    note(ax, X + 188, 96, "Vi phạm dưới 4% với độ tin cậy 95%", c=INK, fs=7.6, bold=True)
    note(ax, X + 188, 62, "Câu vi phạm bị chặn, người đọc thấy mẫu cố định", fs=7.0, style="italic")
    save(f, "fig_T3_diengiai_3khung.png")


if __name__ == "__main__":
    import sys
    for name in sys.argv[1:] or ["t0", "t1", "t2", "tp", "t4", "t3"]:
        globals()[name]()
        print("ok", name)
