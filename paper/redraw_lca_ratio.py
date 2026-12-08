import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from fontTools.ttLib import TTCollection
from pathlib import Path
from tempfile import TemporaryDirectory
import os

font_path = Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"/"simsun.ttc"
cache = TemporaryDirectory(prefix="song-")
col = TTCollection(str(font_path), lazy=True)
cands = {f["name"].getDebugName(6): f for f in col.fonts}
p = Path(cache.name)/"s0.ttf"
(cands.get("SimSun") or col.fonts[0]).save(p)
col.close()
font_manager.fontManager.addfont(str(p))
fam = font_manager.FontProperties(fname=str(p)).get_name()
plt.rcParams["font.family"] = [fam, "DejaVu Serif"]
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.unicode_minus"] = False

FILL_A, EDGE_A = "#E4EEF9", "#7E99B8"
FILL_B, EDGE_B = "#FAEADC", "#BE946E"
FILL_G, EDGE_G = "#E2F0E0", "#8FB588"

fig, ax = plt.subplots(figsize=(11.0, 7.0))
ax.set_xlim(0, 11); ax.set_ylim(0, 7.0); ax.axis("off")

def box(x, y, w, h, text, fc, ec, fs=11):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.06",
        linewidth=0.9, facecolor=fc, edgecolor=ec))
    ax.text(x+w/2, y+h/2, text, ha="center", va="center",
            fontsize=fs, linespacing=1.5)

def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2), arrowstyle="-|>",
        mutation_scale=11, linewidth=0.9, color="#5A6672",
        shrinkA=0, shrinkB=0))

ax.text(0.15, 6.82, "LCA 压缩率参数化结构：d = round(rD)", fontsize=14, ha="left")

Y = 2.35
box(0.15, Y+2.40, 1.25, 0.85, "输入\nx（D 维）", FILL_A, EDGE_A)
box(2.35, Y+3.35, 1.85, 0.80, "投影 W1\nD → d", FILL_A, EDGE_A)
box(2.35, Y+1.45, 1.85, 0.80, "投影 W2\nD → d", FILL_A, EDGE_A)
box(4.85, Y+2.40, 2.05, 0.95, "拼接\n[W1x ; W2x]\n（2d 维）", FILL_B, EDGE_B)
box(7.45, Y+2.40, 1.70, 0.95, "宽度恢复\n（无参数）", FILL_A, EDGE_A)
box(9.55, Y+3.15, 1.30, 0.85, "交叉层输出\nh（D 维）", FILL_G, EDGE_G)
box(9.55, Y+1.60, 1.30, 0.70, "+ 残差 x", FILL_G, EDGE_G)
box(9.55, Y+0.60, 1.30, 0.70, "输出 h + x", FILL_G, EDGE_G)

arrow(1.40, Y+2.90, 2.35, Y+3.70)
arrow(1.40, Y+2.75, 2.35, Y+1.90)
arrow(4.20, Y+3.70, 4.85, Y+3.00)
arrow(4.20, Y+1.90, 4.85, Y+2.75)
arrow(6.90, Y+2.87, 7.45, Y+2.87)
arrow(9.15, Y+2.87, 9.55, Y+3.50)
arrow(10.20, Y+3.15, 10.20, Y+2.30)
arrow(10.20, Y+1.60, 10.20, Y+1.30)

# 表格区
ax.text(0.15, 1.98, "宽度恢复的三种情形", fontsize=12.5, ha="left")

rows = [
    ("r < 0.5", "（2d < D）", "沿特征维重复并截取到 D 维", "参数量随 d 减小"),
    ("r = 0.5", "（2d = D）", "直接输出（原始 LCA 路径）", "d = D/2，与源码一致"),
    ("r > 0.5", "（2d > D）", "补齐到 D 的整数倍，再按组求和", "参数量随 d 增大"),
    ("r = 1.0", "（完整投影）", "单个 D×D 矩阵，无拼接与恢复", "不创建 γ、β"),
]
colx = [0.15, 3.55, 7.85]
top = 1.66
rh = 0.315
ax.plot([0.15, 10.85], [top, top], color="#9AA5AD", linewidth=0.8)
for i, (a, a2, b, c) in enumerate(rows):
    yy = top - rh*(i+1) + 0.09
    ax.text(colx[0], yy, a, fontsize=10.5, ha="left", va="center")
    ax.text(colx[0]+0.86, yy, a2, fontsize=9.5, ha="left", va="center", color="#555555")
    ax.text(colx[1], yy, b, fontsize=10.5, ha="left", va="center")
    ax.text(colx[2], yy, c, fontsize=10.5, ha="left", va="center")
ax.plot([0.15, 10.85], [top-rh*len(rows), top-rh*len(rows)], color="#9AA5AD", linewidth=0.8)

ax.text(0.15, -0.10, "注：宽度恢复不含可学习参数，压缩率只改变投影矩阵与仿射参数规模。",
        fontsize=10, ha="left", color="#444444")

fig.tight_layout()
fig.savefig("figures/fig_lca_ratio.png", dpi=150)
plt.close(fig)
print("OK")
try:
    cache.cleanup()
except Exception:
    pass
