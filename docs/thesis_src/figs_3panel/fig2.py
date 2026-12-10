from sty import *
import numpy as np

f, ax = fig(12, 5.0)
H = 500
# ---------- Panel A: walk cũ vs mới (dữ liệu thật Bảng 4.4) ----------
panel(ax, 10, 12, 376, H - 24, "A", "Random walk cũ dừng quá sớm", "số bước đi qua cạnh, trung bình 3 seed (Bảng 4.4)")
# mini illustration
def mini(y0, new):
    pts = [(60, y0), (130, y0 + 18), (200, y0), (270, y0 + 18), (340, y0)]
    for i in range(4):
        line(ax, *pts[i], *pts[i + 1], c="#AEB8BF", lw=1.2)
    for i, (x, y) in enumerate(pts):
        node(ax, x, y, 9, GRAY_L, LINE)
    if not new:
        node(ax, 200, y0, 9, TEAL_L, TEAL)
        arrow(ax, 210, y0 + 10, 262, y0 + 22, c=RED, lw=1.4, rad=-0.35)
        node(ax, 270, y0 + 18, 9, RED_L, RED)
        note(ax, 270, y0 - 6, "nút cụt → dừng", c=RED, fs=7)
    else:
        node(ax, 200, y0, 9, TEAL_L, TEAL)
        arrow(ax, 200, y0 + 14, 262, y0 + 24, c=TEAL, lw=1.4, rad=-0.4)
        arrow(ax, 272, y0 + 6, 210, y0 - 6, c=TEAL, lw=1.2, rad=-0.4)
        arrow(ax, 190, y0 - 6, 140, y0 + 6, c=TEAL, lw=1.2, rad=-0.4)
        note(ax, 200, y0 - 28, "đi ngược cạnh + khởi động lại", c=TEAL, fs=7)
note(ax, 30, 408, "Cũ", c=RED, fs=8.5, ha="left", bold=True); mini(392, False)
note(ax, 30, 342, "Mới", c=TEAL, fs=8.5, ha="left", bold=True); mini(326, True)
# bar chart (real numbers)
data = [("Online Boutique", 0.31, 7.64), ("Sock Shop", 0.60, 11.14), ("Train Ticket", 0.40, 4.88)]
x0, x1, ytop = 120, 360, 255
sc = (x1 - x0) / 12
for i, (n, a, b) in enumerate(data):
    y = ytop - i * 62
    note(ax, x0 - 8, y - 8, n, c=INK, fs=7.5, ha="right")
    ax.add_patch(FancyBboxPatch((x0, y), max(a * sc, 2), 14, boxstyle="round,pad=0,rounding_size=3", fc=RED, ec="none"))
    note(ax, x0 + a * sc + 6, y + 7, f"{a:.2f}".replace(".", ","), c=RED, fs=7, ha="left")
    ax.add_patch(FancyBboxPatch((x0, y - 18), b * sc, 14, boxstyle="round,pad=0,rounding_size=3", fc=TEAL, ec="none"))
    note(ax, x0 + b * sc + 6, y - 11, f"{b:.2f}".replace(".", ","), c=TEAL, fs=7, ha="left")
line(ax, x0, 70, x0, 275, c=LINE, lw=0.8)
note(ax, x0 + 4 * sc, 60, "4", fs=6.5); note(ax, x0 + 8 * sc, 60, "8", fs=6.5); note(ax, x0 + 12 * sc, 60, "12 bước", fs=6.5)
note(ax, 198, 36, "K* = 2 bước là đủ cho 90% cặp gốc–nạn nhân", c=INK, fs=7.5, bold=True)
arrow(ax, 388, 250, 406, 250, c=INK, lw=1.6, ms=12)

# ---------- Panel B: PPR từ Redis (ví dụ trong đề án) ----------
X0 = 408
panel(ax, X0, 12, 376, H - 24, "B", "PPR theo ứng viên: “đi dạo” từ Redis", "ví dụ mục 3.4.5: α = 0,15 là xác suất đi tiếp")
pos = {"frontend": (X0 + 80, 330), "cart": (X0 + 190, 330), "redis": (X0 + 300, 330)}
val = {"frontend": 0.004, "cart": 0.128, "redis": 0.869}
def heat(v):
    import matplotlib.colors as mc
    c1 = np.array(mc.to_rgb("#EEF7F5")); c2 = np.array(mc.to_rgb(TEAL))
    t = min(1, v ** 0.45); return tuple(c1 + (c2 - c1) * t)
arrow(ax, X0 + 104, 338, X0 + 164, 338, c="#7C8A94", lw=1.3)
arrow(ax, X0 + 214, 338, X0 + 274, 338, c="#7C8A94", lw=1.3)
arrow(ax, X0 + 274, 320, X0 + 214, 320, c=ORANGE, lw=1.2, ls="--")
arrow(ax, X0 + 164, 320, X0 + 104, 320, c=ORANGE, lw=1.2, ls="--")
note(ax, X0 + 135, 356, "gọi", fs=7); note(ax, X0 + 245, 356, "gọi", fs=7)
note(ax, X0 + 190, 300, "đi ngược, trọng số β = 0,2", c=ORANGE, fs=7)
for k, (x, y) in pos.items():
    node(ax, x, y, 22, heat(val[k]), TEAL, lw=1.5)
    note(ax, x, y + 36, k, c=INK, fs=8)
    note(ax, x, y, f"{val[k]:.3f}".replace(".", ","), c="white" if val[k] > 0.5 else INK, fs=7.5, bold=True)
ax.add_patch(Circle(pos["redis"], 29, fill=False, ec=RED, lw=1.6))
note(ax, X0 + 300, 394, "ứng viên c", c=RED, fs=7.5, bold=True)
note(ax, X0 + 188, 250, r"$\mathbf{p}_c=\alpha\,\mathbf{P}_\beta^{\top}\mathbf{p}_c+(1-\alpha+\alpha\,\mathbf{d}^{\top}\mathbf{p}_c)\,\mathbf{e}_c$", c=INK, fs=10)
items = ["Mỗi bước: đi tiếp với xác suất α = 0,15, còn lại quay về c",
         "Nút cụt: khối lượng được trả về c thay vì mất (số hạng có d)",
         "Số trong nút: xác suất ghé sau hai lượt lặp",
         "Dữ liệu chọn α = 0,15 ở 14/14 fold: tín hiệu nằm gần gốc"]
for i, s in enumerate(items):
    ax.add_patch(Circle((X0 + 30, 196 - i * 34), 4, fc=TEAL, ec="none"))
    note(ax, X0 + 42, 196 - i * 34, s, c=INK, fs=7.4, ha="left")
arrow(ax, X0 + 378, 250, X0 + 396, 250, c=INK, lw=1.6, ms=12)

# ---------- Panel C: RWPE tính trên đồ thị minh họa ----------
X1 = 806
panel(ax, X1, 12, 376, H - 24, "C", "RWPE: “dấu vân tay” vị trí của nút", "xác suất quay về chính nút sau k bước, đồ thị ví dụ 8 dịch vụ")
names = ["gateway", "frontend", "cart", "checkout", "payment", "redis", "orders-db", "catalogue"]
E = [(0, 1), (1, 2), (1, 3), (3, 4), (2, 5), (3, 6), (1, 7), (4, 5), (7, 6)]
n = len(names); A = np.zeros((n, n))
for a, b in E: A[a, b] = A[b, a] = 1
Pm = A / A.sum(1, keepdims=True)
K = 16; R = np.zeros((n, K)); M = np.eye(n)
for k in range(K):
    M = M @ Pm; R[:, k] = np.diag(M)
sel = [(1, "frontend (trung tâm)", BLUE), (0, "gateway (lá, cổng)", ORANGE), (5, "redis (sâu trong đồ thị)", PURPLE)]
gx0, gx1, gy0, gy1 = X1 + 60, X1 + 350, 120, 380
ymax = 0.6
for t in [0, 0.2, 0.4, 0.6]:
    yy = gy0 + t / ymax * (gy1 - gy0); line(ax, gx0, yy, gx1, yy, c="#E1E6EA", lw=0.8)
    note(ax, gx0 - 10, yy, f"{t:.1f}".replace(".", ","), fs=6.5, ha="right")
for k in [1, 4, 8, 12, 16]:
    xx = gx0 + (k - 1) / (K - 1) * (gx1 - gx0); note(ax, xx, gy0 - 14, str(k), fs=6.5)
note(ax, (gx0 + gx1) / 2, gy0 - 32, "số bước k", fs=7)
for idx, lab, c in sel:
    xs = [gx0 + (k) / (K - 1) * (gx1 - gx0) for k in range(K)]
    ys = [gy0 + min(v, ymax) / ymax * (gy1 - gy0) for v in R[idx]]
    ax.plot(xs, ys, color=c, lw=1.8, marker="o", ms=2.6, zorder=3)
for i, (idx, lab, c) in enumerate(sel):
    yy = 60 - i * 0
    ax.add_patch(Circle((X1 + 30 + i * 118, 52), 5, fc=c, ec="none"))
    note(ax, X1 + 40 + i * 118, 52, lab, c=INK, fs=6.6, ha="left")
note(ax, X1 + 188, 410, "Ba nút cùng đồ thị cho ba dãy khác nhau → mô hình biết nút đứng ở đâu", c=INK, fs=7.2)
save(f, "fig_randomwalk_3khung.png")
print("ok")
