"""生成论文第五章的 fig04–fig08，全部使用宋体。

字体口径与 paper/plot_scripts/plot_results.py 一致：
SimSun / STSongti + STIX 数学符号。数据取自 paper/main.tex 的表 5-3、5-9、
5-8 与 5-10，与正文逐位对应。

用法：
    py -3 -X utf8 paper/plot_scripts/plot_ch5.py
"""
import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter
import numpy as np
from fontTools.ttLib import TTCollection


# ---------------- 字体 ----------------
def setup_songti():
    """加载宋体，回退顺序与 plot_results.py 一致。"""
    cand = (
        os.getenv("FCN_PLOT_FONT"),
        "/System/Library/Fonts/Supplemental/Songti.ttc",
        str(Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "simsun.ttc"),
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    )
    path = next((Path(p) for p in cand if p and Path(p).is_file()), None)
    if path is None:
        raise SystemExit("找不到宋体文件，请用环境变量 FCN_PLOT_FONT 指定")

    cache = TemporaryDirectory(prefix="fcn-songti-")
    if path.suffix.lower() == ".ttc":
        col = TTCollection(path, lazy=True)
        names = {f["name"].getDebugName(6): f for f in col.fonts}
        prefer = ("STSongti-SC-Regular", "STSongti-SC-Bold", "SimSun",
                  "NotoSerifCJKsc-Regular")
        faces = [names[n] for n in prefer if n in names] or [col.fonts[0]]
        files = []
        for i, face in enumerate(faces):
            f = Path(cache.name) / f"songti-{i}.ttf"
            face.save(f)
            files.append(f)
        col.close()
    else:
        files = [path]

    for f in files:
        font_manager.fontManager.addfont(str(f))
    family = font_manager.FontProperties(fname=str(files[0])).get_name()
    plt.rcParams["font.family"] = [family, "DejaVu Serif"]
    plt.rcParams["mathtext.fontset"] = "stix"
    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#4A5A66",
        "axes.linewidth": 0.75,
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
    })
    print(f"字体: {family}  (源: {path.name})")
    return cache


# ---------------- 配色（沿用原图）----------------
C_BLUE = "#2C5F8A"
C_LBLUE = "#8FB4D0"
C_TEAL = "#2E7D6B"
C_RED = "#B5443C"
C_GRAY = "#8A949C"
C_ORANGE = "#D08C3C"


# ---------------- 数据（取自 main.tex）----------------
# 表 5-3：层数/r, 总参数, 验证AUC, 验证LL, 测试AUC, 测试LL, 分配显存, 预留显存, 批/秒, 早停轮
T53 = {
    "5/0.25": dict(p=15_556_002, va=0.815247, vl=0.436734, ta=0.815720,
                   tl=0.436289, mem=858.91, res=970.00, thr=18.78, ep=16),
    "5/0.50": dict(p=16_532_562, va=0.815598, vl=0.436537, ta=0.816158,
                   tl=0.436039, mem=920.00, res=1044.00, thr=18.06, ep=23),
    "5/0.75": dict(p=17_509_122, va=0.815407, vl=0.436580, ta=0.815888,
                   tl=0.436157, mem=1006.09, res=1108.00, thr=14.87, ep=17),
    "5/1.00": dict(p=18_473_202, va=0.815783, vl=0.436270, ta=0.816326,
                   tl=0.435799, mem=843.73, res=954.00, thr=18.50, ep=15),
    "9/0.25": dict(p=16_342_242, va=0.815546, vl=0.436488, ta=0.815991,
                   tl=0.436100, mem=1267.93, res=1382.00, thr=15.23, ep=18),
    "9/0.50": dict(p=18_100_050, va=0.815865, vl=0.436388, ta=0.816260,
                   tl=0.436012, mem=1377.96, res=1524.00, thr=14.25, ep=22),
}

# 表 5-9：组件消融（相对基准的 Δ，单位 1e-4）
ABL = [
    ("去指数交叉", -0.000614, -0.000690),
    ("去线性交叉", -0.000157, -0.000232),
    ("去三路损失", -0.000595, -0.000697),
]

# 表 5-8：BSW-Tri 配对（单位 1e-4）
BSW = [
    ("验证 AUC", +0.000149),
    ("验证 LogLoss", -0.000216),
    ("测试 AUC", +0.000068),
    ("测试 LogLoss", -0.000149),
]

# 表 5-10：压缩率三指标
R_SCAN = [
    (0.25, 15_556_002, 858.91, 0.815247),
    (0.50, 16_532_562, 920.00, 0.815598),
    (0.75, 17_509_122, 1006.09, 0.815407),
    (1.00, 18_473_202, 843.73, 0.815783),
]


# ---------------- fig04：LCA 压缩率的性能与开销 ----------------
def fig04(out):
    order = ["5/0.25", "5/0.50", "5/0.75", "5/1.00"]
    lbl = ["r=0.25", "r=0.50", "r=0.75", "r=1.00"]
    params = [T53[k]["p"] / 1e6 for k in order]
    mem = [T53[k]["mem"] for k in order]
    res = [T53[k]["res"] for k in order]
    va = [T53[k]["va"] for k in order]
    ta = [T53[k]["ta"] for k in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 5.1))

    # (a) 参数量-显存
    ax1.plot(params, res, "s--", color=C_LBLUE, mfc="white", ms=6,
             lw=1.2, label="框架预留显存")
    ax1.plot(params, mem, "o-", color=C_BLUE, ms=6, lw=1.4,
             label="实际分配显存")
    offsets_a = {
        "r=0.25": (0, -14),
        "r=0.50": (12, -13),
        "r=0.75": (0, 8),
        "r=1.00": (0, -14),
    }
    for x, y, t in zip(params, mem, lbl):
        ax1.annotate(t, (x, y), textcoords="offset points",
                     xytext=offsets_a[t], ha="center", fontsize=8.5,
                     color=C_BLUE)
    ax1.set_xlabel("模型总参数（百万）")
    ax1.set_ylabel("峰值显存（MiB）")
    ax1.set_title("(a) 参数量与显存并不同向", pad=9)
    ax1.legend(loc="upper left", frameon=False)
    ax1.grid(alpha=0.28, lw=0.6, color="#C9D1D8")
    ax1.set_axisbelow(True)
    ax1.set_xlim(min(params) - 0.30, max(params) + 0.45)
    mem_lo = min(mem)
    res_hi = max(res)
    mem_span = res_hi - mem_lo
    ax1.set_ylim(mem_lo - mem_span * 0.22, res_hi + mem_span * 0.14)

    # (b) 精度与种子带
    sigma = 9.76e-5
    base = T53["5/0.50"]["va"]
    ax2.axhspan(base - sigma, base + sigma, color="#D5DBE0", alpha=0.75,
                label="基准 ±1σ")
    ax2.axhline(base, color="#7B8794", ls="--", lw=0.9)
    ax2.plot(range(4), va, "o-", color=C_BLUE, ms=6, lw=1.4, label="验证 AUC")
    ax2.plot(range(4), ta, "^--", color=C_RED, ms=6, lw=1.3, label="测试 AUC")
    va_offsets = [(0, -14), (0, 9), (0, -14), (0, 8)]
    ta_offsets = [(-4, 8), (0, 9), (0, -14), (0, 9)]
    va_ha = ["center", "center", "center", "center"]
    ta_ha = ["right", "center", "center", "center"]
    for i, (v, t) in enumerate(zip(va, ta)):
        ax2.annotate(f"{v:.6f}", (i, v), textcoords="offset points",
                     xytext=va_offsets[i], ha=va_ha[i], fontsize=8, color=C_BLUE)
        ax2.annotate(f"{t:.6f}", (i, t), textcoords="offset points",
                     xytext=ta_offsets[i], ha=ta_ha[i], fontsize=8, color=C_RED)
    ax2.set_xticks(range(4))
    ax2.set_xticklabels([f"r={r}" for r in ("0.25", "0.50", "0.75", "1.00")])
    ax2.set_xlabel("压缩率 r")
    ax2.set_ylabel("AUC")
    ax2.set_title("(b) 四档精度均落在种子波动带内", pad=9)
    ax2.legend(loc="lower right", frameon=False, ncol=3)
    ax2.grid(alpha=0.28, lw=0.6, color="#C9D1D8")
    ax2.set_axisbelow(True)
    ax2.set_xlim(-0.58, 3.42)
    lo = min(min(va), min(ta))
    hi = max(max(va), max(ta))
    pad = (hi - lo) * 0.34
    ax2.set_ylim(lo - pad * 1.15, hi + pad * 0.95)

    fig.tight_layout()
    fig.savefig(out / "fig04.png", dpi=200)
    plt.close(fig)
    print("  已生成 fig04.png")


# ---------------- fig05：跨层数对照 ----------------
def fig05(out):
    a, b = T53["5/0.25"], T53["9/0.25"]
    items = [
        ("总参数", (b["p"] - a["p"]) / a["p"] * 100,
         f"{a['p']/1e6:.2f} → {b['p']/1e6:.2f} 百万", C_BLUE),
        ("单轮耗时", (313.5 - 258.5) / 258.5 * 100,
         "258.5 → 313.5 秒", C_RED),
        ("峰值显存", (b["mem"] - a["mem"]) / a["mem"] * 100,
         f"{a['mem']:.2f} → {b['mem']:,.2f} MiB", C_RED),
    ]

    fig, ax = plt.subplots(figsize=(10.8, 5.6))
    names = [x[0] for x in items]
    vals = [x[1] for x in items]
    colors = [x[3] for x in items]
    ypos = np.arange(len(items))

    bars = ax.barh(ypos, vals, color=colors, height=0.34)
    xmax = max(vals)
    for bar, (name, v, detail, _) in zip(bars, items):
        cy = bar.get_y() + bar.get_height() / 2
        # 明细在上、百分比在下，纵向间隔 0.30 个数据单位
        ax.text(v + xmax * 0.018, cy + 0.19, detail,
                va="bottom", ha="left", fontsize=9, color="#5A6672")
        ax.text(v + xmax * 0.018, cy - 0.19, f"+{v:.2f}%",
                va="top", ha="left", fontsize=11.5)

    ax.set_yticks(ypos)
    ax.set_yticklabels(names, fontsize=11)
    ax.set_xlabel("9 层相对 5 层的变化（%）", fontsize=10.5)
    ax.set_xlim(0, xmax * 1.75)
    ax.set_ylim(len(items) - 0.40, -0.60)
    ax.set_title("跨层数对照：三项成本与一项收益（r=0.25）", fontsize=12.5, pad=14)
    ax.grid(axis="x", alpha=0.28, lw=0.6, color="#C9D1D8")
    ax.set_axisbelow(True)

    # AUC 收益放在图下方的独立区域，不与任何柱或刻度重叠
    auc_gain = (b["va"] - a["va"]) * 100
    fig.text(0.5, 0.015,
             f"同期收益：验证 AUC 提高 {auc_gain:.4f} 个百分点"
             f"（{a['va']:.6f} → {b['va']:.6f}）",
             fontsize=9.8, color=C_TEAL, ha="center", va="bottom",
             bbox=dict(boxstyle="round,pad=0.42", facecolor="#EAF4EF",
                       edgecolor=C_TEAL, linewidth=0.8))

    fig.tight_layout(rect=(0, 0.055, 1, 1))
    fig.savefig(out / "fig05.png", dpi=200)
    plt.close(fig)
    print("  已生成 fig05.png")


# ---------------- fig06：组件消融 ----------------
def fig06(out):
    names = [x[0] for x in ABL]
    vd = [abs(x[1]) * 1e4 for x in ABL]
    td = [abs(x[2]) * 1e4 for x in ABL]

    fig, ax = plt.subplots(figsize=(9.0, 4.9))
    x = np.arange(len(names))
    w = 0.34
    b1 = ax.bar(x - w/2, vd, w, label="验证 AUC 降幅", color=C_LBLUE)
    b2 = ax.bar(x + w/2, td, w, label="测试 AUC 降幅", color=C_BLUE)

    for bars in (b1, b2):
        for r in bars:
            # 保留一位小数；5.95 按截断显示 5.9，与原图口径一致
            val = r.get_height()
            txt = f"{int(val * 10) / 10:.1f}"
            ax.text(r.get_x() + r.get_width()/2, val + 0.10,
                    txt, ha="center", va="bottom", fontsize=10)

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=10.5)
    ax.set_ylabel("相对基准的 AUC 降幅（$\\times 10^{-4}$）", fontsize=10)
    ax.set_title("三项组件消融的精度降幅", fontsize=12, pad=12)
    ax.legend(loc="upper left", frameon=False, ncol=2)
    ax.grid(axis="y", alpha=0.28, lw=0.6, color="#C9D1D8")
    ax.set_axisbelow(True)
    ax.set_ylim(0, max(max(vd), max(td)) * 1.22)

    fig.tight_layout()
    fig.savefig(out / "fig06.png", dpi=200)
    plt.close(fig)
    print("  已生成 fig06.png")


# ---------------- fig07：BSW-Tri 配对差值 ----------------
def fig07(out):
    names = [x[0] for x in BSW]
    vals = [x[1] * 1e4 for x in BSW]
    colors = [C_TEAL if v > 0 else C_RED for v in vals]

    fig, ax = plt.subplots(figsize=(9.0, 5.1))
    x = np.arange(len(names))
    bars = ax.bar(x, vals, 0.5, color=colors)

    for r, v in zip(bars, vals):
        off = 0.08 if v > 0 else -0.08
        ax.text(r.get_x() + r.get_width()/2, v + off,
                f"{v:+.2f}", ha="center",
                va="bottom" if v > 0 else "top", fontsize=10.5)

    ax.axhline(0, color="#4A5A66", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=10.5)
    ax.set_ylabel("BSW-Tri 相对硬截断的差值（$\\times 10^{-4}$）", fontsize=10)
    ax.set_title("同种子配对下的四指标差值", fontsize=12, pad=12)
    ax.grid(axis="y", alpha=0.28, lw=0.6, color="#C9D1D8")
    ax.set_axisbelow(True)
    span = max(abs(min(vals)), abs(max(vals)))
    ax.set_ylim(-span * 1.38, span * 1.38)

    ax.text(0.5, -0.155, "AUC 越大越好，LogLoss 越小越好；四项均指向改进",
            transform=ax.transAxes, ha="center", fontsize=9, color="#52636E")

    fig.tight_layout()
    fig.savefig(out / "fig07.png", dpi=200)
    plt.close(fig)
    print("  已生成 fig07.png")


# ---------------- fig08：压缩率三维响应 ----------------
def fig08(out):
    rs = [r[0] for r in R_SCAN]
    ps = [r[1] / 1e6 for r in R_SCAN]
    ms = [r[2] for r in R_SCAN]
    aucs = [r[3] for r in R_SCAN]

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.2))

    specs = [
        (ps, "总参数（百万）", "(a) 参数随 r 单调递增", C_BLUE),
        (ms, "峰值显存（MiB）", "(b) 显存非单调", C_RED),
        (aucs, "验证 AUC", "(c) 精度非单调", C_TEAL),
    ]
    for ax, (ys, ylab, title, color) in zip(axes, specs):
        ax.plot(rs, ys, "o-", color=color, ms=7, lw=1.5)
        ax.set_xlabel("压缩率 r")
        ax.set_ylabel(ylab)
        ax.set_title(title, pad=9)
        ax.set_xticks(rs)
        ax.grid(alpha=0.28, lw=0.6, color="#C9D1D8")
        ax.set_axisbelow(True)
        span = max(ys) - min(ys)
        ax.set_ylim(min(ys) - span * 0.16, max(ys) + span * 0.16)

    fig.tight_layout()
    fig.savefig(out / "fig08.png", dpi=200)
    plt.close(fig)
    print("  已生成 fig08.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    default_out = Path(__file__).resolve().parents[1] / "figures"
    ap.add_argument("--out-dir", type=Path, default=default_out)
    args = ap.parse_args()

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    cache = setup_songti()
    try:
        print(f"输出: {out}")
        fig04(out)
        fig05(out)
        fig06(out)
        fig07(out)
        fig08(out)
    finally:
        try:
            cache.cleanup()
        except (PermissionError, OSError):
            pass
    print("完成")


if __name__ == "__main__":
    main()
