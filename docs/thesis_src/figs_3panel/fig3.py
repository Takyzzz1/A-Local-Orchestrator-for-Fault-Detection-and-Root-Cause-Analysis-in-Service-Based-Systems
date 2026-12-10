from sty import *
from matplotlib.patches import Polygon

f, ax = fig(12, 5.0)
H = 500
# ---------- Panel A: P1 tính tay ----------
panel(ax, 10, 12, 376, H - 24, "A", "P1 tính tay tại Redis", "chuẩn hóa từng nguồn rồi cộng có trọng số")
note(ax, 198, 400, r"$\tilde z_m(x)=\frac{z_m(x)-\mu_m}{\sigma_m}\qquad s(x)=\sum_m w_m\,\tilde z_m(x)$", c=INK, fs=10)
cols = [("GATv2 FULL", BLUE_L, BLUE, 0.50), ("MLP", GRAY_L, LINE, 0.25), ("RF", GRAY_L, LINE, 0.40)]
for i, (n, fc, ec, w) in enumerate(cols):
    cx = 70 + i * 92
    box(ax, cx, 350, 80, 40, n, "z̃ = 1", fc=fc, ec=ec, fs=8, subfs=7)
    note(ax, cx, 312, f"× w = {w:.2f}".replace(".", ","), c=TEAL, fs=8, bold=True)
    note(ax, cx, 290, f"= {w:.2f}".replace(".", ","), c=INK, fs=8)
    if i < 2: note(ax, cx + 46, 290, "+", c=INK, fs=10, bold=True)
note(ax, 330, 290, "= 1,15", c=TEAL, fs=10, bold=True)
# ranking bars (real totals)
rk = [("redis", 1.15), ("cart", -0.15), ("checkout", -0.35), ("frontend", -0.65)]
zx = 200; sc = 110
line(ax, zx, 70, zx, 250, c=LINE, lw=0.8)
for i, (n, v) in enumerate(rk):
    y = 230 - i * 42
    c = TEAL if v > 0 else "#B7C2C9"
    x = zx if v > 0 else zx + v * sc
    ax.add_patch(FancyBboxPatch((x, y - 9), abs(v) * sc, 18, boxstyle="round,pad=0,rounding_size=3", fc=c, ec="none"))
    note(ax, 80, y, n, c=INK, fs=8, ha="left", bold=(i == 0))
    note(ax, (zx + v * sc + 8) if v > 0 else (zx + 8), y, f"{v:+.2f}".replace(".", ",").replace("+", "+").replace("-", "−"), c=INK if v > 0 else MUTED, fs=7.5, ha="left")
note(ax, 198, 50, "nhìn từng số hạng là biết nguồn nào đẩy điểm lên", fs=7.2, style="italic")
arrow(ax, 388, 250, 406, 250, c=INK, lw=1.6, ms=12)

# ---------- Panel B: các cách kết hợp ----------
X0 = 408
panel(ax, X0, 12, 376, H - 24, "B", "Bốn cách kết hợp của người hướng dẫn", "Hit@1 tìm gốc: giữ riêng loại lỗi / giữ riêng hệ thống")
rows = [("P0", "mỗi mạng độc lập", "GATv2 FULL 0,8412 / 0,8621", GRAY_L, LINE),
        ("P1", "cộng logit có trọng số", "0,8607 / 0,8814 · chính", TEAL_L, TEAL),
        ("P2", "huấn luyện chung", "bị chặn: dữ liệu không khớp", RED_L, RED),
        ("P3", "Dense trên logit ghép", "0,8231 / 0,8549 · so sánh", BLUE_L, BLUE),
        ("G1–G3", "trọng số theo ngữ cảnh", "G2 0,8545 / 0,8837 · CI chứa 0", PURPLE_L, PURPLE)]
for i, (k, d, r, fc, ec) in enumerate(rows):
    y = 392 - i * 70
    ax.add_patch(FancyBboxPatch((X0 + 18, y - 26), 340, 52, boxstyle="round,pad=0,rounding_size=8", fc=fc if k in ("P1",) else "white", ec=ec, lw=1.6 if k == "P1" else 1.0))
    box(ax, X0 + 52, y, 54, 34, k, fc=fc, ec=ec, fs=9)
    note(ax, X0 + 90, y + 9, d, c=INK, fs=8.2, ha="left", bold=True)
    note(ax, X0 + 90, y - 10, r, c=MUTED, fs=7.4, ha="left")
note(ax, X0 + 188, 52, "P1 vượt RF_full +0,0291 (CI [0,0154; 0,0440]) và +0,0138", fs=7.2, c=INK)
arrow(ax, X0 + 378, 250, X0 + 396, 250, c=INK, lw=1.6, ms=12)

# ---------- Panel C: hiệu chỉnh và từ chối ----------
X1 = 806
panel(ax, X1, 12, 376, H - 24, "C", "Hiệu chỉnh và từ chối", "100 cặp dự báo ảnh hưởng, giữ riêng hệ thống (TP)")
steps = [("logit z", GRAY_L, LINE), ("÷ T", "white", INK), ("softmax", "white", INK), ("p ≥ γ* ?", PURPLE_L, PURPLE)]
for i, (t, fc, ec) in enumerate(steps):
    cx = X1 + 56 + i * 90
    box(ax, cx, 398, 76, 34, t, fc=fc, ec=ec, fs=8.5)
    if i < 3: arrow(ax, cx + 38, 398, cx + 52, 398)
note(ax, X1 + 188, 358, r"$\gamma^{*}=\arg\max_{\gamma:\ \mathrm{Acc}_{fit}(\gamma)\geq 0.70}\ \mathrm{Cov}_{fit}(\gamma)$", c=INK, fs=9.5)
# waffle 10x10 from real TP system-axis numbers: cov 86.73%, acc 79.93%
ans = round(86.73); corr = round(0.7993 * 86.73)
gx, gy, s = X1 + 70, 312, 21
for i in range(100):
    r, c = divmod(i, 10)
    col = TEAL if i < corr else (ORANGE if i < ans else "#D5DBE0")
    ax.add_patch(FancyBboxPatch((gx + c * s, gy - r * s), s - 4, s - 4, boxstyle="round,pad=0,rounding_size=3", fc=col, ec="none"))
lx = X1 + 300
for j, (c, t, v) in enumerate([(TEAL, "trả lời, đúng", corr), (ORANGE, "trả lời, sai", ans - corr), ("#D5DBE0", "từ chối", 100 - ans)]):
    y = 282 - j * 40
    ax.add_patch(FancyBboxPatch((lx - 16, y - 7), 14, 14, boxstyle="round,pad=0,rounding_size=2", fc=c, ec="none"))
    note(ax, lx + 4, y + 6, t, c=INK, fs=7.2, ha="left")
    note(ax, lx + 4, y - 9, f"≈ {v}", c=MUTED, fs=7.2, ha="left")
note(ax, X1 + 188, 82, "Độ phủ 86,73% · đúng 79,93% trên phần được trả lời", c=INK, fs=7.6, bold=True)
note(ax, X1 + 188, 58, "ca dưới ngưỡng γ* → “chưa đủ chắc chắn”, đưa hướng điều tra", fs=7.2, style="italic")
save(f, "fig_ketHop_hieuChinh_3khung.png")
print("ok")
