import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch
from matplotlib import font_manager as fm

for f in fm.findSystemFonts():
    if "Inter" in f:
        try: fm.fontManager.addfont(f)
        except Exception: pass
plt.rcParams.update({"font.family": "Inter", "font.size": 9, "mathtext.fontset": "cm"})

INK = "#1F2A33"; MUTED = "#5B6770"; LINE = "#9AA5AD"; PANEL = "#F7F8FA"; EDGE = "#C9D1D7"
BLUE = "#3B7DD8"; BLUE_L = "#DCE8F8"
GREEN = "#2E9E6A"; GREEN_L = "#D9F0E4"
ORANGE = "#E08A2E"; ORANGE_L = "#FCEBD6"
PURPLE = "#7A5BC7"; PURPLE_L = "#E9E2F7"
RED = "#D9534F"; RED_L = "#F8DEDD"
TEAL = "#1F9E8F"; TEAL_L = "#D6F0EC"
GRAY_L = "#ECEFF2"


def fig(w=12, h=5.2):
    f = plt.figure(figsize=(w, h), dpi=300)
    ax = f.add_axes([0, 0, 1, 1]); ax.set_xlim(0, w * 100); ax.set_ylim(0, h * 100); ax.axis("off")
    return f, ax


def panel(ax, x, y, w, h, letter, title, sub=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=14", fc=PANEL, ec=EDGE, lw=1.0))
    ax.text(x + 16, y + h - 22, letter, fontsize=13, fontweight="bold", color=INK, va="center")
    ax.text(x + 40, y + h - 22, title, fontsize=11.5, fontweight="bold", color=INK, va="center")
    if sub:
        ax.text(x + w / 2, y + h - 46, sub, fontsize=8, color=MUTED, va="center", ha="center", style="italic")


def box(ax, cx, cy, w, h, title, sub=None, fc="white", ec=LINE, lw=1.0, tc=INK, fs=9, bold=True, subfs=7.2):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0,rounding_size=8", fc=fc, ec=ec, lw=lw))
    if sub:
        ax.text(cx, cy + 7, title, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", color=tc)
        ax.text(cx, cy - 9, sub, ha="center", va="center", fontsize=subfs, color=MUTED)
    else:
        ax.text(cx, cy, title, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", color=tc)


def arrow(ax, x1, y1, x2, y2, c=LINE, lw=1.2, ls="-", rad=0.0, ms=9):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=ms, color=c, lw=lw, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def line(ax, x1, y1, x2, y2, c=LINE, lw=1.0, ls="-"):
    ax.plot([x1, x2], [y1, y2], color=c, lw=lw, ls=ls, solid_capstyle="round", zorder=1)


def node(ax, x, y, r=11, fc=BLUE_L, ec=BLUE, lw=1.4, label=None, fs=7, z=3):
    ax.add_patch(Circle((x, y), r, fc=fc, ec=ec, lw=lw, zorder=z))
    if label: ax.text(x, y, label, ha="center", va="center", fontsize=fs, color=INK, zorder=z + 1)


def note(ax, x, y, s, c=MUTED, fs=7.5, ha="center", style="normal", bold=False):
    ax.text(x, y, s, ha=ha, va="center", fontsize=fs, color=c, style=style, fontweight="bold" if bold else "normal")


def save(f, name):
    f.savefig(name, dpi=300, facecolor="white")
    plt.close(f)
