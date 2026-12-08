import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from fontTools.ttLib import TTCollection
from pathlib import Path
from tempfile import TemporaryDirectory
import os
from PIL import Image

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

FIG = Path("figures/chapter6")
CH5 = Path("figures/chapter5")

PAGES = {
    "preview_1": [
        ("01  Field importance", CH5/"field_importance.png", (0.00, 0.50, 1.00, 0.48)),
        ("02  Input robustness", FIG/"input_robustness.png", (0.00, 0.00, 0.49, 0.48)),
        ("03  Temporal windows", FIG/"temporal_window.png", (0.51, 0.00, 0.49, 0.48)),
    ],
    "preview_2": [
        ("04  Time decay", FIG/"time_decay.png", (0.00, 0.50, 1.00, 0.48)),
        ("05  Decision profit", FIG/"decision_profit.png", (0.00, 0.00, 0.49, 0.48)),
        ("06  Seed stability", FIG/"seed_stability.png", (0.51, 0.00, 0.49, 0.48)),
    ],
    "preview_3": [
        ("07  Group performance", FIG/"group_performance.png", (0.00, 0.50, 1.00, 0.48)),
        ("A  Missing features", FIG/"scene_missing_features.png", (0.00, 0.00, 0.49, 0.48)),
        ("B  Ad decisions", FIG/"scene_ad_decision.png", (0.51, 0.00, 0.49, 0.48)),
    ],
}

for name, slots in PAGES.items():
    fig = plt.figure(figsize=(14.4, 10.4), facecolor="white")
    for title, img_path, rect in slots:
        ax = fig.add_axes(rect)
        ax.axis("off")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.text(0.015, 0.96, title, fontsize=13, ha="left", va="top")
        if not img_path.is_file():
            ax.text(0.5, 0.5, "（缺图）", ha="center", va="center", fontsize=11, color="#999")
            continue
        im = Image.open(img_path)
        iw, ih = im.size
        # 保持宽高比：在 0.90 高度带内按比例缩放
        band_h = 0.84
        band_w = 0.96
        ar = ih / iw
        if band_w * ar <= band_h:
            dw = band_w
            dh = band_w * ar
        else:
            dh = band_h
            dw = band_h / ar
        x0 = (1 - dw) / 2
        y0 = 0.92 - dh
        ax.imshow(im, extent=[x0, x0+dw, y0, y0+dh], aspect="auto")
    out = FIG / f"{name}.png"
    fig.savefig(out, dpi=100, facecolor="white")
    plt.close(fig)
    print(f"已重绘 {name}")

try: cache.cleanup()
except Exception: pass
