from sty import *

f, ax = fig(12, 5.4)
H = 540
# ---------- Panel A ----------
panel(ax, 10, 12, 376, H - 24, "A", "Dựng đồ thị tri thức động", "chỉ giữ bằng chứng xuất hiện trước thời điểm cắt t_c")
box(ax, 90, 440, 120, 46, "JSON snapshot", "log · trace · metric", fc="white")
box(ax, 290, 440, 150, 46, "Tiền xử lý", "lọc t_c · hợp đồng dữ liệu", fc=GRAY_L, ec=LINE)
arrow(ax, 150, 440, 214, 440)
box(ax, 204, 372, 250, 44, "T0 · bộ phân giải vai trò", "gán vai trò: cổng · nghiệp vụ · CSDL", fc=GREEN_L, ec=GREEN, lw=1.3)
arrow(ax, 290, 417, 250, 395)
arrow(ax, 204, 350, 204, 326)
# graph
P = {"gw": (80, 270), "fe": (160, 290), "cart": (250, 300), "chk": (200, 215), "pay": (320, 230), "redis": (330, 160), "db": (120, 150), "cat": (70, 200)}
role = {"gw": (BLUE_L, BLUE), "fe": (BLUE_L, BLUE), "cart": (GREEN_L, GREEN), "chk": (GREEN_L, GREEN), "pay": (GREEN_L, GREEN), "redis": (ORANGE_L, ORANGE), "db": (ORANGE_L, ORANGE), "cat": (GREEN_L, GREEN)}
obs = [("gw", "fe"), ("fe", "cart"), ("fe", "chk"), ("chk", "pay"), ("cart", "redis"), ("chk", "db"), ("fe", "cat")]
inf = [("pay", "redis"), ("cat", "db")]
for a, b in obs:
    (x1, y1), (x2, y2) = P[a], P[b]; line(ax, x1, y1, x2, y2, c="#7C8A94", lw=1.3)
for a, b in inf:
    (x1, y1), (x2, y2) = P[a], P[b]; line(ax, x1, y1, x2, y2, c="#B05A5A", lw=1.2, ls="--")
for k, (x, y) in P.items():
    fc, ec = role[k]; node(ax, x, y, 14, fc, ec)
ax.add_patch(Circle(P["redis"], 21, fill=False, ec=RED, lw=1.8, zorder=2))
note(ax, P["redis"][0] + 2, P["redis"][1] - 32, "gốc nghi vấn", c=RED, fs=7.5, bold=True)
labels = {"gw": "gateway", "fe": "frontend", "cart": "cart", "chk": "checkout", "pay": "payment", "redis": "redis", "db": "orders-db", "cat": "catalogue"}
off = {"gw": (0, 24), "fe": (0, 24), "cart": (0, 24), "chk": (-44, 0), "pay": (0, 24), "redis": (44, 0), "db": (0, -25), "cat": (-12, -25)}
for k, s in labels.items():
    note(ax, P[k][0] + off[k][0], P[k][1] + off[k][1], s, c=INK, fs=7)
# legend
ly = 52
node(ax, 40, ly, 7, BLUE_L, BLUE); note(ax, 52, ly, "cổng / giao diện", ha="left", fs=7)
node(ax, 150, ly, 7, GREEN_L, GREEN); note(ax, 162, ly, "nghiệp vụ", ha="left", fs=7)
node(ax, 232, ly, 7, ORANGE_L, ORANGE); note(ax, 244, ly, "CSDL / cache", ha="left", fs=7)
line(ax, 40, 30, 64, 30, c="#7C8A94", lw=1.3); note(ax, 70, 30, "cạnh quan sát (trace)", ha="left", fs=7)
line(ax, 200, 30, 224, 30, c="#B05A5A", lw=1.2, ls="--"); note(ax, 230, 30, "cạnh từ tài liệu kiến trúc", ha="left", fs=7)
arrow(ax, 388, 270, 406, 270, c=INK, lw=1.6, ms=12)

# ---------- Panel B ----------
X0 = 408
panel(ax, X0, 12, 376, H - 24, "B", "Đặc trưng đồ thị và hai mô hình gốc", "cùng bộ đặc trưng cho MLP và GATv2 FULL")
# feature chips
chips = [("Walk hai chiều + restart", "4,88–11,14 bước"), ("PPR theo ứng viên", "α = 0,15 · β = 0,2"), ("RWPE", "k = 1…16"), ("z-score telemetry", "trần 30")]
for i, (t, s) in enumerate(chips):
    cx = X0 + 100 + (i % 2) * 184; cy = 440 - (i // 2) * 52
    box(ax, cx, cy, 172, 44, t, s, fc=TEAL_L, ec=TEAL, fs=8.2)
arrow(ax, X0 + 192, 364, X0 + 192, 344)
# one GATv2 layer
note(ax, X0 + 192, 330, "Một lớp GATv2 tại nút i", c=INK, fs=8.5, bold=True)
ny = [292, 252, 212]
cols = [(BLUE_L, BLUE), (GREEN_L, GREEN), (ORANGE_L, ORANGE)]
for (y, (fc, ec)), lab in zip(zip(ny, cols), ["h₁", "h₂", "h₃"]):
    node(ax, X0 + 40, y, 12, fc, ec, label=lab, fs=7)
    arrow(ax, X0 + 54, y, X0 + 98, 252 + (y - 252) * 0.25, c=LINE, lw=1.0, ms=7)
box(ax, X0 + 140, 252, 84, 52, "Chú ý", "softmax → α_ji", fc=PURPLE_L, ec=PURPLE, fs=8.5, subfs=6.8)
arrow(ax, X0 + 182, 252, X0 + 206, 252)
ax.add_patch(Circle((X0 + 222, 252), 15, fc="white", ec=INK, lw=1.1)); note(ax, X0 + 222, 252, "Σ", c=INK, fs=11)
arrow(ax, X0 + 237, 252, X0 + 258, 252)
ax.add_patch(Circle((X0 + 272, 252), 13, fc="white", ec=INK, lw=1.1)); note(ax, X0 + 272, 252, "+", c=INK, fs=11)
ax.add_patch(FancyArrowPatch((X0 + 272, 300), (X0 + 272, 266), arrowstyle="-|>", mutation_scale=8, color=LINE, lw=1.0, connectionstyle="arc3,rad=0"))
note(ax, X0 + 300, 304, "residual hᵢ", fs=6.8)
arrow(ax, X0 + 285, 252, X0 + 306, 252)
box(ax, X0 + 336, 252, 56, 40, "LN", "ELU", fc="white", ec=INK, fs=8.5, subfs=6.8)
note(ax, X0 + 192, 176, r"$e_{ji}=\mathbf{a}^\top\mathrm{LeakyReLU}(f_L(\mathbf{h}_j)+f_R(\mathbf{h}_i)+\mathbf{W}_E\mathbf{r}_{ji})$", c=INK, fs=8.5)
note(ax, X0 + 192, 154, "attention động: thứ hạng hàng xóm đổi theo nút nhận i", fs=7)
# stacking
box(ax, X0 + 110, 100, 190, 52, "GATv2 FULL", "L lớp · Jumping Knowledge · nút ảo", fc=BLUE_L, ec=BLUE, lw=1.3, fs=9)
box(ax, X0 + 300, 100, 130, 52, "MLP baseline", "không truyền tin", fc="white", ec=LINE, fs=9)
note(ax, X0 + 192, 52, "MLP là thước đo: GATv2 phải hơn MLP thì truyền tin mới có ích", fs=7, style="italic")
arrow(ax, X0 + 378, 270, X0 + 396, 270, c=INK, lw=1.6, ms=12)

# ---------- Panel C ----------
X1 = 806
panel(ax, X1, 12, 376, H - 24, "C", "Kết hợp logit và quyết định", "theo định hướng P0–P3 của người hướng dẫn")
src = [("GATv2 FULL", "truyền tin", BLUE_L, BLUE), ("MLP", "không cạnh", GRAY_L, LINE), ("RF", "mốc mạnh", GRAY_L, LINE), ("max_z", "chỉ cho TP", ORANGE_L, ORANGE)]
for i, (t, sb, fc, ec) in enumerate(src):
    cx = X1 + 54 + i * 90
    box(ax, cx, 446, 82, 38, t, sb, fc=fc, ec=ec, fs=7.6, subfs=6.4)
    arrow(ax, cx, 427, X1 + 188, 404, c=LINE, lw=0.9, ms=7)
box(ax, X1 + 192, 384, 260, 40, "P1 · cộng logit có trọng số", fc=TEAL_L, ec=TEAL, lw=1.6, fs=9.2)
note(ax, X1 + 192, 350, r"$s(x)=\sum_{m} w_m\,\tilde z_m(x),\quad w_m\geq 0$", c=INK, fs=9)
note(ax, X1 + 192, 327, "so sánh: P0 độc lập · P3 Dense · G1–G3 có cổng · P2 bị chặn (dữ liệu không khớp)", fs=6.6)
arrow(ax, X1 + 192, 315, X1 + 192, 297)
box(ax, X1 + 192, 278, 260, 36, "Hiệu chỉnh nhiệt độ T", "softmax(z / T), T chọn trên OOF", fc="white", ec=INK, fs=8.5, subfs=6.8)
arrow(ax, X1 + 192, 260, X1 + 192, 244)
# diamond
from matplotlib.patches import Polygon
cx, cy = X1 + 192, 222
ax.add_patch(Polygon([[cx, cy + 22], [cx + 62, cy], [cx, cy - 22], [cx - 62, cy]], closed=True, fc=PURPLE_L, ec=PURPLE, lw=1.2))
note(ax, cx, cy, "p ≥ γ* ?", c=INK, fs=8.5, bold=True)
arrow(ax, cx - 62, cy, X1 + 98, cy, c=GREEN); arrow(ax, X1 + 98, cy, X1 + 98, 190, c=GREEN)
arrow(ax, cx + 62, cy, X1 + 290, cy, c=ORANGE); arrow(ax, X1 + 290, cy, X1 + 290, 190, c=ORANGE)
note(ax, X1 + 112, cy + 10, "có", c=GREEN, fs=7.5, bold=True); note(ax, X1 + 274, cy + 10, "không", c=ORANGE, fs=7.5, bold=True)
box(ax, X1 + 98, 160, 168, 56, "Trả lời", "T1 lỗi · T2 gốc · TP ảnh hưởng", fc=GREEN_L, ec=GREEN, lw=1.3, fs=9)
box(ax, X1 + 290, 160, 160, 56, "Từ chối", "hướng điều tra · top-3", fc=ORANGE_L, ec=ORANGE, lw=1.3, fs=9)
arrow(ax, X1 + 98, 132, X1 + 150, 104); arrow(ax, X1 + 290, 132, X1 + 236, 104)
box(ax, X1 + 192, 86, 300, 36, "T4 · Đề xuất xử lý", "playbook có nhãn rủi ro · người vận hành xác nhận", fc=PURPLE_L, ec=PURPLE, fs=8.5, subfs=6.8)
arrow(ax, X1 + 192, 68, X1 + 192, 56)
box(ax, X1 + 192, 40, 300, 30, "T3 · LLM cục bộ chỉ diễn đạt lại", fc="white", ec=LINE, fs=8)
save(f, "fig_kientruc_3khung.png")
print("ok")
