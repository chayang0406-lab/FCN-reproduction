"""生成第 3 章整体技术路线图（PDF、SVG 和 PNG）。"""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fontTools.ttLib import TTCollection
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


CANVAS_W = 1800
CANVAS_H = 1100
OUTPUT_DIR = Path(__file__).resolve().parent / "figures"

BLUE_FILL = "#DCE9F5"
BLUE_EDGE = "#7E99B8"
ORANGE_FILL = "#F7E7D9"
ORANGE_EDGE = "#BE946E"
GREEN_FILL = "#DDEEE3"
GREEN_EDGE = "#789987"
GRAY_FILL = "#F6F6F6"
GRAY_EDGE = "#A5A5A5"
TEXT = "#202020"
ARROW = "#4D5964"


def register_chinese_font():
    font_file = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "simsun.ttc"
    cache = TemporaryDirectory(prefix="roadmap-font-")
    collection = TTCollection(str(font_file), lazy=True)
    fonts = {font["name"].getDebugName(6): font for font in collection.fonts}
    single_font = Path(cache.name) / "simsun.ttf"
    (fonts.get("SimSun") or collection.fonts[0]).save(single_font)
    collection.close()
    font_manager.fontManager.addfont(str(single_font))
    family = font_manager.FontProperties(fname=str(single_font)).get_name()
    return family, cache


FONT_FAMILY, FONT_CACHE = register_chinese_font()
plt.rcParams["font.family"] = [FONT_FAMILY, "DejaVu Serif"]
plt.rcParams["axes.unicode_minus"] = False

fig, ax = plt.subplots(figsize=(9, 5.5), dpi=180)
ax.set_xlim(0, CANVAS_W)
ax.set_ylim(CANVAS_H, 0)
ax.axis("off")


def rounded_box(x, y, w, h, fill, edge, radius=10, linewidth=1.4, dashed=False):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        facecolor=fill,
        edgecolor=edge,
        linewidth=linewidth,
        linestyle=(0, (5, 4)) if dashed else "solid",
    )
    ax.add_patch(patch)
    return patch


def module_container(x, y, w, h, edge):
    rounded_box(x, y, w, h, "#FFFFFF", edge, radius=14, linewidth=1.6)


def module_title(x, y, w, text, fill, edge):
    rounded_box(x, y, w, 56, fill, edge, radius=8, linewidth=1.2)
    ax.text(
        x + 22,
        y + 28,
        text,
        ha="left",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color=TEXT,
    )


def stage_box(x, y, w, h, title, lines, fill, edge):
    rounded_box(x, y, w, h, fill, edge, radius=8, linewidth=1.25)
    ax.text(
        x + w / 2,
        y + h * 0.27,
        title,
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color=TEXT,
    )
    ax.text(
        x + w / 2,
        y + h * 0.70,
        lines,
        ha="center",
        va="center",
        fontsize=10.5,
        color=TEXT,
        linespacing=1.35,
    )


def card(x, y, w, h, text, fill=BLUE_FILL, edge=BLUE_EDGE):
    rounded_box(x, y, w, h, fill, edge, radius=7, linewidth=1.15)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=10.5,
        color=TEXT,
        linespacing=1.30,
    )


def simple_box(x, y, w, h, text, fill, edge, fontsize=10.8):
    rounded_box(x, y, w, h, fill, edge, radius=8, linewidth=1.25)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=TEXT,
        linespacing=1.32,
    )


def arrow(x1, y1, x2, y2):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=15,
            linewidth=1.35,
            color=ARROW,
            shrinkA=0,
            shrinkB=0,
        )
    )


# 模块一：独立的大规模数据处理实验
module_container(40, 25, 1720, 285, ORANGE_EDGE)
module_title(70, 50, 930, "模块一  大规模数据处理实验（Spark 支线）", ORANGE_FILL, ORANGE_EDGE)
rounded_box(1060, 55, 650, 46, "#FFFFFF", ORANGE_EDGE, radius=7, linewidth=1.0, dashed=True)
ax.text(
    1385,
    78,
    "独立补充实验：不进入 FCN 模型训练流程",
    ha="center",
    va="center",
    fontsize=9.5,
    color="#6C5138",
)

simple_box(
    90,
    140,
    350,
    130,
    "iPinYou 原始训练集\n15,395,258 条记录\n16 个字段",
    ORANGE_FILL,
    ORANGE_EDGE,
)
simple_box(
    545,
    140,
    350,
    130,
    "Spark 与 pandas\n词表统计对照",
    ORANGE_FILL,
    ORANGE_EDGE,
)
simple_box(
    1050,
    115,
    600,
    80,
    "统计一致性\n键集合、频次分布、词表规模",
    GREEN_FILL,
    GREEN_EDGE,
    9.6,
)
simple_box(
    1050,
    210,
    600,
    80,
    "处理效率\n运行耗时、吞吐量、并行配置",
    GREEN_FILL,
    GREEN_EDGE,
    9.6,
)
arrow(441, 205, 544, 205)
ax.plot([896, 972], [205, 205], color=ARROW, linewidth=1.35)
ax.plot([972, 972], [155, 250], color=ARROW, linewidth=1.35)
arrow(972, 155, 1049, 155)
arrow(972, 250, 1049, 250)


# 模块二：FCN 复现、改进与评价主线
module_container(40, 345, 1720, 720, BLUE_EDGE)
module_title(70, 370, 650, "模块二  FCN 模型复现与优化", BLUE_FILL, BLUE_EDGE)
rounded_box(1435, 375, 275, 46, "#FFFFFF", BLUE_EDGE, radius=7, linewidth=1.0)
ax.text(1572.5, 398, "核心研究主线", ha="center", va="center", fontsize=11.5, fontweight="bold", color="#425F7D")

simple_box(
    165,
    455,
    500,
    135,
    "数据准备\n公开代码与四个数据集\n统一数据预处理和训练配置",
    BLUE_FILL,
    BLUE_EDGE,
)
simple_box(
    935,
    455,
    500,
    135,
    "基线复现\nFCN 模型独立复现\n形成统一对照基准",
    BLUE_FILL,
    BLUE_EDGE,
)
arrow(666, 522.5, 934, 522.5)

rounded_box(180, 645, 1440, 220, "#F9FCFF", BLUE_EDGE, radius=10, linewidth=1.25)
ax.text(220, 680, "模型改进：方案 A–E", ha="left", va="center", fontsize=12.5, fontweight="bold", color=TEXT)
scheme_cards = [
    (220, "方案 A\nLCA 压缩率"),
    (500, "方案 B\n辅助损失权重"),
    (780, "方案 C\n字段裁剪"),
    (1060, "方案 D\n随机遮蔽"),
    (1340, "方案 E\n概率校准"),
]
for x, text in scheme_cards:
    card(x, 720, 240, 105, text)

arrow(1185, 591, 1185, 644)

simple_box(
    650,
    895,
    500,
    135,
    "实验分析\n消融实验 · 参数实验\n预测性能与资源开销",
    GREEN_FILL,
    GREEN_EDGE,
    10.2,
)
simple_box(
    1270,
    895,
    430,
    135,
    "离线应用评估\n鲁棒性 · 适应性\n决策能力 · 可靠性",
    GREEN_FILL,
    GREEN_EDGE,
    10.2,
)
arrow(900, 866, 900, 894)
arrow(1151, 962.5, 1269, 962.5)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
for suffix in ("pdf", "svg", "png"):
    kwargs = {"bbox_inches": "tight", "pad_inches": 0.04}
    if suffix == "png":
        kwargs["dpi"] = 320
    fig.savefig(OUTPUT_DIR / f"overall_research_roadmap.{suffix}", **kwargs)

plt.close(fig)
try:
    FONT_CACHE.cleanup()
except (PermissionError, OSError):
    pass
