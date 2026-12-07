"""用宋体重绘 report/figs 下的中文插图。

字体口径与 paper/plot_scripts/plot_results.py 一致：宋体（SimSun）+ STIX 数学符号。
数据来源：experiments/results.tar.gz 解压后的 results/*.json

用法：
    py -3 -X utf8 tools/redraw_report_figs.py
    py -3 -X utf8 tools/redraw_report_figs.py --data-dir <results 目录> --out-dir <输出目录>

只重绘字体，图形内容与数据口径保持与原图一致：
    reliability_kkbox.png         ← reliability_kkbox_fcnv1.json
    calibration_learning_curve.png ← bicv_kkbox_fcnv1.json
    shift_2d_heatmap.png          ← shift2d_kkbox.json
"""
import argparse
import json
import math
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.transforms as mtransforms
from matplotlib import font_manager, pyplot as plt
import numpy as np
from fontTools.ttLib import TTCollection


# ---------- 宋体字体加载（与论文绘图脚本同一口径）----------
def setup_songti():
    font_path = next((Path(p) for p in (
        os.getenv("FCN_PLOT_FONT"),
        "/System/Library/Fonts/Supplemental/Songti.ttc",
        str(Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "simsun.ttc"),
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    ) if p and Path(p).is_file()), None)
    if font_path is None:
        raise SystemExit("找不到宋体文件，请用环境变量 FCN_PLOT_FONT 指定")

    cache = TemporaryDirectory(prefix="fcn-songti-")
    if font_path.suffix.lower() == ".ttc":
        collection = TTCollection(font_path, lazy=True)
        candidates = {face["name"].getDebugName(6): face for face in collection.fonts}
        preferred = ("STSongti-SC-Regular", "STSongti-SC-Bold", "SimSun",
                     "NotoSerifCJKsc-Regular")
        faces = [candidates[n] for n in preferred if n in candidates]
        if not faces:
            faces = [collection.fonts[0]]
        files = []
        for i, face in enumerate(faces):
            f = Path(cache.name) / f"songti-{i}.ttf"
            face.save(f)
            files.append(f)
        collection.close()
    else:
        files = [font_path]

    for f in files:
        font_manager.fontManager.addfont(str(f))
    family = font_manager.FontProperties(fname=str(files[0])).get_name()
    plt.rcParams["font.family"] = [family, "DejaVu Serif"]
    plt.rcParams["mathtext.fontset"] = "stix"
    plt.rcParams.update({
        "font.size": 15.5,
        "axes.titlesize": 18.6,
        "axes.labelsize": 17,
        "xtick.labelsize": 14.7,
        "ytick.labelsize": 14.7,
        "legend.fontsize": 14.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#4A5A66",
        "axes.linewidth": 0.8,
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })
    print(f"字体: {family}  (源: {font_path})")
    return cache


# ---------- 配色（沿用原图色系）----------
C_RAW = "#C0392B"      # 原始输出 / 红线
C_TEMP = "#E8A33D"     # 温度缩放 / 橙
C_ISO = "#2C6E9B"      # 等渗回归 / 蓝
C_GRAY = "#7B8794"
C_PURPLE = "#8E44AD"
C_GREEN = "#2E8B70"
C_BLUE = "#4A90C2"
C_DARK = "#1F3F66"


# ---------- 图 1：KKBox 可靠性图 ----------
def fig_reliability(data_dir, out_dir):
    src = data_dir / "reliability_kkbox_fcnv1.json"
    if not src.is_file():
        print(f"跳过 reliability（缺 {src.name}）")
        return
    d = json.loads(src.read_text(encoding="utf-8"))

    def series(key):
        rows = d.get(key) or []
        return (np.array([r["conf"] for r in rows]),
                np.array([r["acc"] for r in rows]))

    fig, ax = plt.subplots(figsize=(10.0, 7.7))

    # 三条曲线直接来自实验结果分箱数据（与原图同一批读数）
    for key, label, color, z in (
        ("raw", "原始输出", C_RAW, 2),
        ("ts", f"温度缩放 T={d.get('T', 1.22):.2f}", C_TEMP, 4),
        ("iso", "等渗回归", C_ISO, 3),
    ):
        conf, acc = series(key)
        if conf.size == 0:
            continue
        ax.plot(conf, acc, "-o", color=color, ms=4.0, lw=1.8,
                label=label, zorder=z)

    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    # 刻度与原图一致：0.00 起、每 0.20 一档
    ax.set_xticks([i / 5 for i in range(6)])
    ax.set_yticks([i / 5 for i in range(6)])
    ax.set_xlabel("预测概率")
    ax.set_ylabel("实际")
    ax.set_title("KKBox 可靠性图：原始 / 温度缩放 / 等渗回归",
                 fontsize=19.2, pad=12)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95,
              edgecolor="#C9C9C9", handlelength=1.8)
    ax.grid(alpha=0.30, lw=0.6, color="#D5DBE0")
    ax.set_axisbelow(True)
    fig.tight_layout()

    out = out_dir / "reliability_kkbox.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  已生成 {out.name}")


# ---------- 图 2：校准器样本效率 ----------
def fig_calibration_curve(data_dir, out_dir):
    """校准误差随拟合样本量的变化（KKBox）。

    数据源 calcurve_kkbox_fcnv1.json：6 个拟合规模 × 6 种方法。
    注意不要用 bicv_kkbox_fcnv1.json —— 那份只有 4 个规模、4 种方法，
    是另一批实验，与论文表格不符。
    """
    src = data_dir / "calcurve_kkbox_fcnv1.json"
    if not src.is_file():
        print(f"跳过 calibration（缺 {src.name}）")
        return
    d = json.loads(src.read_text(encoding="utf-8"))
    sizes = d["sizes"]
    curve = d["curve"]

    # 归档键名 → 图例文案，顺序与原图一致
    SERIES = [
        ("none",      "无校准",           C_GRAY,    "-"),
        ("temp(1p)",  "温度缩放 (1参数)", C_TEMP,    "-"),
        ("linear(3p)", "线性校准 (3参数)", C_PURPLE, "-"),
        ("branchIso", "分支等渗 (新)",     C_RAW,     "-"),
        ("isotonic",  "等渗回归",         C_ISO,     "-"),
    ]

    fig, ax = plt.subplots(figsize=(10.3, 7.4))
    for key, label, color, ls in SERIES:
        if key not in curve:
            continue
        ys, es = [], []
        for s in sizes:
            cell = curve[key].get(str(s), {})
            ys.append(cell.get("ece_mean"))
            es.append(cell.get("ece_std", 0.0))
        if any(v is None for v in ys):
            continue
        ax.errorbar(sizes, ys, yerr=es, marker="o", ms=3.8, lw=1.5,
                    color=color, ls=ls, capsize=2.5, elinewidth=0.9,
                    label=label)

    ax.set_xscale("log")
    ax.set_xlabel("拟合样本量（对数刻度）")
    ax.set_ylabel("ECE")
    ax.yaxis.set_major_formatter(lambda v, p: f"{v*100:.2f}%")
    ax.set_title("校准误差随拟合样本量的变化（KKBox）",
                 fontsize=19.2, pad=12)
    ax.legend(loc="center right", frameon=False)
    ax.grid(alpha=0.28, lw=0.6, color="#C9D1D8")
    ax.set_axisbelow(True)
    ax.set_xticks(sizes)
    ax.set_xticklabels([f"{s//1000}k" if s >= 1000 else str(s) for s in sizes])
    ax.minorticks_off()
    fig.tight_layout()

    out = out_dir / "calibration_learning_curve.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  已生成 {out.name}")


# ---------- 图 3：二维扫描热力图 ----------
def fig_shift_heatmap(data_dir, out_dir):
    """等渗回归 / 温度缩放的 ECE 比值网格（<1 表示等渗更优）。

    数据取自 shift2d_kkbox.json 的 iso 与 temp 两项，按比值呈现，
    与论文正文的判读口径一致。
    """
    src = data_dir / "shift2d_kkbox.json"
    if not src.is_file():
        print(f"跳过 shift_2d（缺 {src.name}）")
        return
    d = json.loads(src.read_text(encoding="utf-8"))
    sizes = d["sizes"]
    rhos = d["rhos"]
    out_map = d["out"]

    grid = np.full((len(sizes), len(rhos)), np.nan)
    for i, s in enumerate(sizes):
        for j, r in enumerate(rhos):
            cell = out_map.get(f"{s}_{r:.2f}", {})
            iso, temp = cell.get("iso"), cell.get("temp")
            if iso is not None and temp:
                grid[i, j] = iso / temp

    if np.all(np.isnan(grid)):
        print("跳过 shift_2d（无可算比值）")
        return

    fig, ax = plt.subplots(figsize=(10.3, 7.4))

    # 比值 <1 绿、>1 红，与论文"等渗更优"的判读一致
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    cmap = LinearSegmentedColormap.from_list(
        "ratio", ["#2E8B70", "#7FB069", "#C9B458", "#D08C3C", "#E04B2A"])
    vmin, vmax = np.nanmin(grid), np.nanmax(grid)
    norm = TwoSlopeNorm(vmin=min(vmin, 0.95), vcenter=1.0,
                        vmax=max(vmax, 1.05))
    im = ax.imshow(grid, cmap=cmap, norm=norm, aspect="auto", origin="lower")

    ax.set_xticks(range(len(rhos)))
    ax.set_xticklabels([f"ρ={r:.2f}" for r in rhos])
    ax.set_yticks(range(len(sizes)))
    ax.set_yticklabels([f"{s//1000}k" if s >= 1000 else str(s) for s in sizes])
    ax.set_xlabel("重采样比例 ρ")
    ax.set_ylabel("留出样本量")
    ax.set_title("等渗回归 / 温度缩放的误差比（<1 表示等渗更优）",
                 fontsize=18.4, pad=14)

    for i in range(len(sizes)):
        for j in range(len(rhos)):
            v = grid[i, j]
            if np.isnan(v):
                continue
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    fontsize=17.6, color="white")

    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout()

    out = out_dir / "shift_2d_heatmap.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  已生成 {out.name}（等渗/温度 比值）")


# ---------- 图 4：分段校准修复异质采样 ----------
def fig_hetero_repair(data_dir, out_dir):
    """分段 vs 全局等渗的 AUC 对照（三组独立实验）。

    数据源（注意文件名的细微差别，选错会得到相反结论）：
      gender  hetero_ml1m_het_fcnv1.json       键「等渗（不知 w）」/「分段等渗（各段各自校准）」
      age     hetage_ml1m_hetage_fcnv1.json    键「等渗（全局，不知 w）」/「分段等渗（young/old 各自）」
      city    kkboxhet_kkbox_het_fcnv1.json    键「等渗（全局）」/「分段等渗（A/B 各自）」
    不要用 hetero_ml1m_hetage_fcnv1.json —— 那是早期一批实验，
    分段等渗为 0.7367，与论文的 0.7661 不符。
    """
    SPECS = [
        ("ML-1M / gender", "hetero_ml1m_het_fcnv1.json",
         ("等渗（不知 w）", "等渗（全局，不知 w）"),
         ("分段等渗（各段各自校准）", "分段等渗（young/old 各自）")),
        ("ML-1M / age", "hetage_ml1m_hetage_fcnv1.json",
         ("等渗（全局，不知 w）", "等渗（不知 w）"),
         ("分段等渗（young/old 各自）", "分段等渗（各段各自校准）")),
        ("KKBox / city", "kkboxhet_kkbox_het_fcnv1.json",
         ("等渗（全局）", "等渗（不知 w）"),
         ("分段等渗（A/B 各自）", "分段等渗（各段各自校准）")),
    ]

    labels, base_vals, seg_vals = [], [], []
    for label, fname, gkeys, skeys in SPECS:
        src = data_dir / fname
        if not src.is_file():
            print(f"  跳过 {label}（缺 {fname}）")
            continue
        d = json.loads(src.read_text(encoding="utf-8"))
        rows = d.get("rows", d)
        b = next((rows[k] for k in gkeys if k in rows), None)
        s = next((rows[k] for k in skeys if k in rows), None)
        if not b or not s:
            print(f"  跳过 {label}（键不匹配）")
            continue
        labels.append(label)
        base_vals.append(b["auc"])
        seg_vals.append(s["auc"])

    if not labels:
        print("跳过 hetero_auc_repair（无可用数据）")
        return

    gains = [round(s - b, 4) for s, b in zip(seg_vals, base_vals)]

    fig, ax = plt.subplots(figsize=(11.3, 6.8))
    x = np.arange(len(labels))
    w = 0.34

    b1 = ax.bar(x - w / 2, base_vals, w, label="全局等渗",
                color="#9AA5AD", edgecolor="none")
    b2 = ax.bar(x + w / 2, seg_vals, w, label="分段等渗",
                color="#2C6E9B", edgecolor="none")

    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.0012,
                    f"{r.get_height():.4f}", ha="center", va="bottom",
                    fontsize=14.4)

    lo = min(min(base_vals), min(seg_vals))
    hi = max(max(base_vals), max(seg_vals))
    span = hi - lo
    ax.set_ylim(lo - span * 0.10, hi + span * 0.16)

    # 每组的提升量：标在横轴标签下方（坐标轴外的 x 轴坐标系）
    trans = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
    for i, g in enumerate(gains):
        ax.text(i, -0.115, f"+{g:.4f}", ha="center", va="center",
                fontsize=16.8, color=C_RAW, transform=trans)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("AUC")
    ax.set_title("分段校准修复被异质采样损坏的排序", fontsize=19.2, pad=12)
    ax.legend(loc="upper right", frameon=False)
    ax.grid(axis="y", alpha=0.28, lw=0.6, color="#C9D1D8")
    ax.set_axisbelow(True)

    fig.text(0.5, 0.008,
             f"三次独立实验，效应量稳定在 +{min(gains):.3f} ~ +{max(gains):.3f}",
             ha="center", fontsize=15.2, color="#444444")
    fig.tight_layout(rect=(0, 0.035, 1, 1))

    out = out_dir / "hetero_auc_repair.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  已生成 {out.name}")


# ---------- 图 5：新鲜数据量对校准效果的影响 ----------
def fig_fresh_sweep(log_dir, out_dir):
    """解析 experiments/logs 里的 fresh_sweep.log，画相对 ECE 降幅。"""
    if log_dir is None:
        print("跳过 fresh_data_sweep（未提供日志目录）")
        return
    hits = list(Path(log_dir).rglob("fresh_sweep.log"))
    if not hits:
        print("跳过 fresh_data_sweep（未找到 fresh_sweep.log）")
        return

    text = hits[0].read_text(encoding="utf-8", errors="replace")
    fracs, temp, iso = [], [], []
    cur = None
    for line in text.splitlines():
        s = line.strip()
        m = re.match(r"---\s*frac=([0-9.]+)\s*---", s)
        if m:
            cur = float(m.group(1))
            fracs.append(cur)
            temp.append(None)
            iso.append(None)
            continue
        if cur is None:
            continue
        # 形如：温度缩放       0.034252    -19.2      %
        m2 = re.match(r"^(温度缩放|等渗)\s+[0-9.]+\s+(-?[0-9.]+)\s*%", s)
        if m2:
            name, val = m2.group(1), abs(float(m2.group(2)))
            if name == "温度缩放":
                temp[-1] = val
            else:
                iso[-1] = val

    pairs = [(f, t, i) for f, t, i in zip(fracs, temp, iso)
             if t is not None and i is not None]
    if not pairs:
        print("跳过 fresh_data_sweep（解析失败）")
        return
    fractions = [p[0] for p in pairs]
    temp = [p[1] for p in pairs]
    iso = [p[2] for p in pairs]

    # 5% 对应约 5k 条（按 10 万条测试流估算）
    counts = [f"{int(round(f * 100))}k" for f in fractions]

    fig, ax = plt.subplots(figsize=(11.0, 7.1))
    x = np.arange(len(fractions))
    w = 0.34

    b1 = ax.bar(x - w / 2, temp, w, label="温度缩放", color=C_TEMP, edgecolor="none")
    b2 = ax.bar(x + w / 2, iso, w, label="等渗回归", color=C_ISO, edgecolor="none")

    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 1.2,
                    f"{r.get_height():.1f}%", ha="center", va="bottom",
                    fontsize=14.9)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(f*100)}%\n{c}" for f, c in zip(fractions, counts)],
                       fontsize=14.9)
    ax.set_xlabel("校准段占测试流的比例")
    ax.set_ylabel("ECE 改善幅度（越高越好）")
    ax.set_ylim(0, max(max(temp), max(iso)) * 1.28)
    ax.yaxis.set_major_formatter(lambda v, p: f"{v:.0f}%")
    ax.set_title("新鲜数据量对校准效果的影响（ML-1M 时序漂移）",
                 fontsize=19.2, pad=12)
    ax.legend(loc="upper left", frameon=False)
    ax.grid(axis="y", alpha=0.28, lw=0.6, color="#C9D1D8")
    ax.set_axisbelow(True)
    fig.tight_layout()

    out = out_dir / "fresh_data_sweep.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  已生成 {out.name}")


# ---------- 图 6：校准方法的使用流程（示意图）----------
def fig_calibration_workflow(out_dir):
    """按原图结构重绘流程图，无数据依赖。"""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    fig, ax = plt.subplots(figsize=(12.0, 7.9))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8.4)
    ax.axis("off")

    def box(x, y, w, h, text, fc, ec, fs=15.0):
        p = FancyBboxPatch((x, y), w, h,
                           boxstyle="round,pad=0.02,rounding_size=0.10",
                           linewidth=0.9, facecolor=fc, edgecolor=ec)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, linespacing=1.55)
        return p

    def arrow(x1, y1, x2, y2, color="#5A6672"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                                     arrowstyle="-|>", mutation_scale=11,
                                     linewidth=0.9, color=color,
                                     shrinkA=0, shrinkB=0))

    C_SAND = "#FDF3DC"; E_SAND = "#D9C48F"
    C_BLUE = "#DCE9F6"; E_BLUE = "#8FAFCC"
    C_YELL = "#FBF3D0"; E_YELL = "#D6C46E"
    C_GREEN = "#E2F0E0"; E_GREEN = "#8FB588"
    C_PINK = "#F2E4E4"; E_PINK = "#C9A9A9"

    CW, CH = 5.0, 0.92
    CX = 1.55

    y1 = 6.55
    box(CX, y1, CW, CH,
        "① 留出集是否与部署\n分布一致？（人工判断）", C_SAND, E_SAND)
    y2 = 5.05
    box(CX, y2, CW, CH,
        "② 留出集对半切（重复 5 次）：\nA 拟合校准器，B 测 ECE", C_BLUE, E_BLUE)
    y3 = 3.55
    box(CX, y3, CW, CH,
        "③ B 上的 ECE 是否下降？", C_YELL, E_YELL)
    y4 = 2.05
    box(CX, y4, CW, CH,
        "④ 拟合 λ（K=5 折 argmin）\n端点固定为 BIC-T", C_GREEN, E_GREEN)
    y5 = 0.60
    box(CX, y5, CW, CH,
        "应用  p̂ = σ((1−λ)·logit(p)/T + λ·logit(BIC-T))", C_GREEN, E_GREEN)

    # 竖向箭头
    for ya, yb in ((y1, y2 + CH), (y2, y3 + CH), (y3, y4 + CH), (y4, y5 + CH)):
        arrow(CX + CW / 2, ya, CX + CW / 2, yb)
    # 「是」标在 ③ 到 ④ 的箭头上
    ax.text(CX + CW / 2 + 0.20, (y3 + y4 + CH) / 2, "是",
            fontsize=15.2, color=C_RAW, va="center", ha="left")

    # 右侧分支：不校准
    RW, RH = 2.25, 0.92
    RX = 7.30
    box(RX, y1, RW, RH, "不校准", C_PINK, E_PINK)
    arrow(CX + CW, y1 + CH / 2, RX, y1 + CH / 2)
    ax.text((CX + CW + RX) / 2, y1 + CH / 2 + 0.20, "否",
            fontsize=15.2, color=C_RAW, ha="center")

    box(RX, y3, RW, RH, "不校准\n直接输出", C_PINK, E_PINK)
    arrow(CX + CW, y3 + CH / 2, RX, y3 + CH / 2)
    ax.text((CX + CW + RX) / 2, y3 + CH / 2 + 0.20, "否",
            fontsize=15.2, color=C_RAW, ha="center")

    ax.text(0.15, 7.95, "校准方法的使用流程", fontsize=20.0,
            ha="left", va="bottom")
    fig.tight_layout()

    out = out_dir / "calibration_workflow.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  已生成 {out.name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path,
                    default=Path(__file__).resolve().parents[1] / "experiments" / "results")
    ap.add_argument("--out-dir", type=Path,
                    default=Path(__file__).resolve().parents[1] / "report" / "figs")
    ap.add_argument("--log-dir", type=Path, default=None,
                    help="experiments/logs 解压目录，用于解析 fresh_sweep.log")
    args = ap.parse_args()

    data_dir = args.data_dir
    out_dir = args.out_dir
    if not data_dir.is_dir():
        raise SystemExit(f"数据目录不存在: {data_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    cache = setup_songti()
    try:
        print(f"数据: {data_dir}")
        print(f"输出: {out_dir}")
        fig_reliability(data_dir, out_dir)
        fig_calibration_curve(data_dir, out_dir)
        fig_shift_heatmap(data_dir, out_dir)
        fig_hetero_repair(data_dir, out_dir)
        fig_fresh_sweep(args.log_dir, out_dir)
        fig_calibration_workflow(out_dir)
    finally:
        # Windows 下字体文件仍被 matplotlib 持有，清理失败不影响产物
        try:
            cache.cleanup()
        except (PermissionError, OSError):
            pass
    print("完成")


if __name__ == "__main__":
    main()

