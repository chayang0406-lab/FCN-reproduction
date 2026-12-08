import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon
from fontTools.ttLib import TTCollection
from pathlib import Path
from tempfile import TemporaryDirectory
import os

fp = Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"/"simsun.ttc"
cache = TemporaryDirectory(prefix="song-")
col = TTCollection(str(fp), lazy=True)
c = {f["name"].getDebugName(6): f for f in col.fonts}
p = Path(cache.name)/"s0.ttf"
(c.get("SimSun") or col.fonts[0]).save(p)
col.close()
font_manager.fontManager.addfont(str(p))
fam = font_manager.FontProperties(fname=str(p)).get_name()
plt.rcParams["font.family"] = [fam, "DejaVu Serif"]
plt.rcParams["axes.unicode_minus"] = False

FA, EA = "#E4EEF9", "#7E99B8"
FG, EG = "#E2F0E0", "#8FB588"
FP, EP = "#F2E4E4", "#C9A9A9"
FY, EY = "#FDF6E3", "#C9B458"

fig, ax = plt.subplots(figsize=(9.6, 10.4))
ax.set_xlim(0, 9.6); ax.set_ylim(0, 10.4); ax.axis("off")

def box(cx, cy, w, h, text, fc, ec, fs=11):
    ax.add_patch(FancyBboxPatch((cx-w/2, cy-h/2), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.06",
        linewidth=0.9, facecolor=fc, edgecolor=ec))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, linespacing=1.55)

def diamond(cx, cy, w, h, text, fs=10.5):
    ax.add_patch(Polygon([[cx, cy+h/2], [cx+w/2, cy], [cx, cy-h/2], [cx-w/2, cy]],
        closed=True, facecolor=FY, edgecolor=EY, linewidth=0.9))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs)

def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2), arrowstyle="-|>",
        mutation_scale=11, linewidth=0.9, color="#5A6672", shrinkA=0, shrinkB=0))

CX = 4.5
BW, BH = 6.0, 0.80

ax.text(0.2, 10.05, "FCN 模型复现实验流程", fontsize=15, ha="left")

# 步骤定义：(中心y, 主文本, 副文本)
steps = [
    (9.35, "① 读取数据文件与特征映射", "核对 dataset_id、字段清单、词表规模"),
    (8.05, "② 加载配置", "固定结构、超参数与随机种子"),
    (6.75, "③ 实例化 FCN", "统计总参数量与层数"),
]
for cy, t1, t2 in steps:
    box(CX, cy, BW, BH, t1 + "\n" + t2, FA, EA, 10.5)

# 判定框 1
D1Y = 5.35
diamond(CX, D1Y, 3.6, 1.05, "参数量 / 层数符合？")

# 后续步骤
steps2 = [
    (4.25, "④ 训练", "以验证集 AUC 早停并保存最优权重"),
    (2.95, "⑤ 加载最优权重", "计算验证集与测试集的 AUC、LogLoss"),
]
for cy, t1, t2 in steps2:
    box(CX, cy, BW, BH, t1 + "\n" + t2, FA, EA, 10.5)

# 判定框 2
D2Y = 1.55
diamond(CX, D2Y, 4.4, 1.05, "与作者记录、多种子区间一致？", 10)

# 最终
box(CX, 0.35, BW, BH, "⑦ 认定为复现基准，作为改进实验的对照", FG, EG, 10.5)

# 竖向箭头
pairs = [(9.35-BH/2, 8.05+BH/2), (8.05-BH/2, 6.75+BH/2),
         (6.75-BH/2, D1Y+0.525),
         (D1Y-0.525, 4.25+BH/2), (4.25-BH/2, 2.95+BH/2),
         (2.95-BH/2, D2Y+0.525),
         (D2Y-0.525, 0.35+BH/2)]
for y1, y2 in pairs:
    arrow(CX, y1, CX, y2)

# 「是」标注
ax.text(CX+0.16, (D1Y-0.525+4.25+BH/2)/2, "是", fontsize=10.5, color="#C0392B", ha="left", va="center")
ax.text(CX+0.16, (D2Y-0.525+0.35+BH/2)/2, "是", fontsize=10.5, color="#C0392B", ha="left", va="center")

# 右侧分支 1
box(8.45, D1Y, 1.85, 0.72, "终止并\n检查配置", FP, EP, 10)
arrow(CX+1.8, D1Y, 7.52, D1Y)
ax.text((CX+1.8+7.52)/2, D1Y+0.16, "否", fontsize=10.5, color="#C0392B", ha="center")

# 右侧分支 2
box(8.45, D2Y, 1.85, 0.72, "排查后重跑", FP, EP, 10)
arrow(CX+2.2, D2Y, 7.52, D2Y)
ax.text((CX+2.2+7.52)/2, D2Y+0.16, "否", fontsize=10.5, color="#C0392B", ha="center")

fig.tight_layout()
fig.savefig("figures/fig_reproduction_flow.png", dpi=150)
plt.close(fig)
print("OK")
try: cache.cleanup()
except Exception: pass
