"""Render the seven CSV-backed figures and two mechanism diagrams.

Run from any directory: python paper/plot_scripts/plot_results.py
Optional --paper-dir and --output-dir override input and figure roots.
"""
import argparse
import csv
import math
import os
from pathlib import Path
import statistics
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.ticker import MaxNLocator, PercentFormatter
from fontTools.ttLib import TTCollection

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--paper-dir", type=Path, default=Path(__file__).resolve().parents[1])
parser.add_argument("--output-dir", type=Path)
args = parser.parse_args()
output = args.output_dir or args.paper_dir / "figures"
font_path = next((Path(path) for path in (
    os.getenv("FCN_PLOT_FONT"),
    "/System/Library/Fonts/Supplemental/Songti.ttc",
    str(Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "simsun.ttc"),
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
) if path and Path(path).is_file()), None)
if font_path is None:
    parser.error("Set FCN_PLOT_FONT to a Songti/SimSun font file.")
font_cache = TemporaryDirectory(prefix="fcn-songti-")
if font_path.suffix.lower() == ".ttc":
    collection = TTCollection(font_path, lazy=True)
    candidates = {face["name"].getDebugName(6): face for face in collection.fonts}
    preferred = ("STSongti-SC-Regular", "STSongti-SC-Bold", "SimSun", "NotoSerifCJKsc-Regular")
    faces = [candidates[name] for name in preferred if name in candidates]
    if not faces:
        faces = [collection.fonts[0]]
    files = []
    for index, face in enumerate(faces):
        file = Path(font_cache.name) / f"songti-{index}.ttf"
        face.save(file)
        files.append(file)
    collection.close()
else:
    files = [font_path]
for file in files:
    font_manager.fontManager.addfont(file)
family = font_manager.FontProperties(fname=files[0]).get_name()
plt.rcParams["font.family"] = [family, "DejaVu Serif"]
plt.rcParams["mathtext.fontset"] = "stix"
print(f"Figure typeface: {family}; math: STIX")
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#657583",
    "axes.linewidth": .65, "xtick.major.width": .6, "ytick.major.width": .6,
    "axes.unicode_minus": False, "pdf.fonttype": 42, "svg.fonttype": "none"})

BASE, MASK, TRIM, COMBO, BETA = "#667E94", "#518BB3", "#BE8153", "#57967F", "#9173AC"
PALE_BLUE, PALE_GREEN, PALE_ORANGE, PALE_PURPLE = "#E5EEF7", "#E4F0E9", "#F8ECDD", "#EEE7F5"
GRAY = "#E8EDF1"
MODELS = {"clean_base": ("原始 FCN", BASE), "clean_drop": ("分阶段遮蔽", MASK),
          "cnoip": ("裁剪 IP", TRIM), "ccombo": ("裁剪 + 遮蔽", COMBO)}
SCHEMA = {
    "field_vocab_known": "field vocab_size:i",
    "field_robustness": "model seed:i field auc_full:f auc_missing:f delta_auc:f delta_logloss:f?",
    "random_missing": "model seed:i q:f auc:f",
    "temporal_window": "config train_start_frac:f train_end_frac:f n_train:i seed:i auc:f logloss:f epochs:i",
    "time_decay": "config decay_lambda:m n_train:i seed:i auc:f logloss:f epochs:i",
    "decision_profit": "rho:i raw_profit:f calib_profit:f diff:f diff_ci_low:f diff_ci_high:f",
    "seed_stability": "model seed:i? auc:f logloss:f? epochs:i?",
    "group_performance": "field segment n:i n_pos:i ctr_pct:f auc:f auc_gap_vs_overall:f",
    "coldstart_summary": "field oov_pct:f auc_oov:f auc_other:f",
}

def require(condition, message):
    if not condition:
        raise ValueError(message)

def read(name):
    types = [tuple((item + ":s").split(":")[:2]) for item in SCHEMA[name].split()]
    with (args.paper_dir / "figdata" / f"{name}.csv").open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        require(reader.fieldnames == [key for key, _ in types], f"{name}: unexpected columns")
        rows = []
        for idx, row in enumerate(reader, 2):
            record = {}
            for key, tag in types:
                val = row[key].strip()
                if tag.endswith("?") and val in ("", "-"):
                    parsed = None
                elif tag.startswith("i"):
                    parsed = int(val)
                elif tag.startswith("f") or (tag == "m" and val != "boot"):
                    parsed = float(val)
                    require(math.isfinite(parsed), f"{name}:{idx}: nonfinite {key}")
                else:
                    require(bool(val), f"{name}:{idx}: blank {key}")
                    parsed = val
                if key.startswith("auc") and "gap" not in key and parsed is not None:
                    require(0 <= parsed <= 1, f"{name}:{idx}: AUC outside [0,1]")
                record[key] = parsed
            rows.append(record)
    require(rows, f"{name}: empty")
    print(f"{name}: {len(rows)} rows; {', '.join(key for key, _ in types)}")
    return rows

def unique(rows, *fields):
    keys = {tuple(r[k] for k in fields) for r in rows}
    require(len(keys) == len(rows), f"Duplicate key: {fields}")

def save(fig, name, chapter=6):
    folder = output / f"chapter{chapter}"
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(folder / f"{name}.{ext}", dpi=320, facecolor="white")
    plt.close(fig)

def grid(ax, axis="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color="#DDE5EC", linewidth=.55)

def dots(ax, groups, metric, ylabel, colors):
    for x, (name, rows) in enumerate(groups):
        rows = sorted(rows, key=lambda r: r["seed"])
        values = [r[metric] for r in rows]
        require(values and all(v is not None for v in values), f"Missing {metric} for {name}")
        positions = [x + .17*(i/max(len(values)-1, 1)-.5) for i in range(len(values))]
        ax.scatter(positions, values, s=19, color=colors[x], alpha=.9, zorder=3)
        ax.hlines(statistics.mean(values), x-.22, x+.22, color="#253746", linewidth=1.25, zorder=4)
    ax.set_xticks(range(len(groups)), [name for name, _ in groups])
    ax.set_xlim(-.5, len(groups)-.5)
    ax.set_ylabel(ylabel)
    grid(ax)

def group_rows(rows, key, order):
    return [(value, [r for r in rows if r[key] == value]) for value in order]

data = {name: read(name) for name in SCHEMA}
field = data["field_robustness"]
# Nonblank delta_logloss identifies the separate complete scan in this export.
scan = [r for r in field if r["model"] == "clean_base" and r["seed"] == 2024 and r["delta_logloss"] is not None]
key_field = [r for r in field if r["delta_logloss"] is None]
unique(scan, "field")
unique(key_field, "model", "seed", "field")
require(len(scan) == 16 and len({r["auc_full"] for r in scan}) == 1, "Expected one 16-field complete scan")
for r in field:
    require(abs(r["auc_missing"] - r["auc_full"] - r["delta_auc"]) < 2.1e-6, "Inconsistent field AUC difference")
for name, rows in group_rows(key_field, "model", MODELS):
    require({r["field"] for r in rows} == {"slotid", "useragent"}, f"Incomplete field coverage: {name}")
    require({r["seed"] for r in rows if r["field"] == "slotid"} ==
            {r["seed"] for r in rows if r["field"] == "useragent"}, f"Uneven seeds: {name}")
    print(f"  key-field {name}: {sorted({r['seed'] for r in rows})}")

scan = sorted(scan, key=lambda r: r["auc_missing"]-r["auc_full"])
vocab_rows = data["field_vocab_known"]
unique(vocab_rows, "field")
vocab = {r["field"]: r["vocab_size"] for r in vocab_rows}
require(all(v > 0 for v in vocab.values()), "Nonpositive vocabulary size")
require(set(vocab) <= {r["field"] for r in scan}, "Unknown vocabulary field")
fig,(ax,bx)=plt.subplots(1,2,figsize=(6.55, 4.8),sharey=True,layout="constrained")
values = [r["auc_full"]-r["auc_missing"] for r in scan]
key_fields = {"slotid","useragent"}
other = "#A7BDCD"
colors = [TRIM if r["field"] == "IP" else MASK if r["field"] in key_fields else other for r in scan]
indices = list(range(len(scan)))
for i,row in enumerate(scan):
    if row["field"]=="IP":
        for panel in (ax,bx):
            panel.axhspan(i-.41,i+.41,color=PALE_ORANGE,zorder=0)
ax.barh(indices,values,color=colors,height=.58,zorder=3)
for i,(row,value,color) in enumerate(zip(scan,values,colors)):
    field=row["field"]
    if field in key_fields or field == "IP" or value >= .008:
        if field == "IP":
            ax.scatter(value,i,s=12,color=TRIM,zorder=4)
        ax.annotate(f"{value:.6f}" if field=="IP" else f"{value:.4f}",(value,i),
                    xytext=(4,0),textcoords="offset points",va="center",
                    fontsize=7.9,color=color if field=="IP" else "#253746")
    if field in vocab:
        size=vocab[field]
        bx.barh(i,size/1000,color=color,height=.58,zorder=3)
        bx.annotate(f"{size:,}",(size/1000,i),xytext=(-4,0),textcoords="offset points",
                    ha="right",va="center",fontsize=8.1,color="#192633")
    else:
        bx.text(.055,i,"—",transform=bx.get_yaxis_transform(),ha="left",va="center",color="#81909A")
ax.set(yticks=indices,yticklabels=[r["field"] for r in scan],ylim=(len(scan)-.5,-.5),
       xlim=(min(values)-.0023,max(values)*1.22),xlabel="AUC 降幅",title="(a) 字段缺失的影响")
bx.set(xlim=(0,max(vocab.values())/1000*1.10),xlabel="词表规模（千）",title="(b) 字段词表规模")
bx.tick_params(axis="y",left=False,labelleft=False)
ax.axvline(0,color=BASE,linewidth=.55,zorder=2)
for label,row in zip(ax.get_yticklabels(),scan):
    if row["field"]=="IP":
        label.set_color(TRIM)
for panel in (ax,bx):
    grid(panel,"x")
fig.supxlabel("词表栏中的横线表示暂无对应记录",fontsize=7.9,color="#52636E")
save(fig, "field_importance", 5)

random = data["random_missing"]
unique(random, "model", "seed", "q")
require(all(0 <= r["q"] <= 1 for r in random), "Invalid missing probability")
q_grid = sorted({r["q"] for r in random})
require(q_grid[0] == 0, "Missing full-input baseline")
fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.55, 3.44), sharey=True, layout="constrained")
models = ("clean_base", "clean_drop")
fields = ("slotid", "useragent")
means = {}
for i, model in enumerate(models):
    label, color = MODELS[model]
    rows = [r for r in key_field if r["model"] == model]
    n = len({r["seed"] for r in rows})
    for x, field_name in enumerate(fields):
        values = [r["auc_full"]-r["auc_missing"] for r in rows if r["field"] == field_name]
        xpos = x + .18*(2*i-1)
        mean = statistics.mean(values)
        means[model,field_name] = mean
        ax.bar(xpos,mean,width=.29,color=color,alpha=.28,
               label=f"{label}（{n}）" if x == 0 else None)
        ax.scatter([xpos]*len(values), values, facecolors="white", edgecolors=color, s=19, linewidth=.8)
        ax.hlines(mean,xpos-.12,xpos+.12,color=color,linewidth=1.4)
field_ticks = [f"{f}\n降幅减小 {1-means['clean_drop',f]/means['clean_base',f]:.1%}" for f in fields]
ax.set(xticks=[0,1],xticklabels=field_ticks,xlim=(-.5,1.5),ylabel="AUC 降幅",title="(a) 关键字段整列缺失")
ax.legend(loc="upper center",frameon=False,ncol=1)
grid(ax)
losses = {model: {q: [] for q in q_grid} for model in models}
for model,seed in sorted({(r["model"],r["seed"]) for r in random}):
    rows = sorted((r for r in random if (r["model"],r["seed"]) == (model,seed)),key=lambda r:r["q"])
    require([r["q"] for r in rows] == q_grid,f"Incomplete q grid for {model}/{seed}")
    full_auc = rows[0]["auc"]
    for r in rows:
        losses[model][r["q"]].append(full_auc-r["auc"])
for model in models:
    label,color=MODELS[model]
    means_q=[statistics.mean(losses[model][q]) for q in q_grid]
    bx.plot(q_grid,means_q,color=color,lw=1.05,marker="D",markersize=3.3,
            label=f"{label}（{len(losses[model][0])}）")
    for q in q_grid:
        values=losses[model][q]
        if len(values)>1 and q>0:
            offsets=[.014*(i/(len(values)-1)-.5) for i in range(len(values))]
            bx.scatter([q+d for d in offsets],values,s=14,edgecolors=color,
                       facecolors="white",linewidth=.65,zorder=4)
q_labels = [f"{q:g}" if q==0 else
            f"{q:g}\n降幅减小 {1-statistics.mean(losses['clean_drop'][q])/statistics.mean(losses['clean_base'][q]):.1%}"
            for q in q_grid]
bx.set(title="(b) 样本级随机缺失",xlabel="随机缺失概率 $q$",ylim=(0,None))
bx.set_xticks(q_grid,q_labels)
bx.legend(frameon=False,loc="upper left")
grid(bx)
save(fig, "input_robustness")

window = data["temporal_window"]
decay = data["time_decay"]
unique(window, "config", "seed")
unique(decay, "config", "seed")
baseline_window = {r["seed"]: (r["auc"], r["logloss"], r["epochs"], r["n_train"]) for r in window if r["config"] == "ml1m_w08"}
baseline_decay = {r["seed"]: (r["auc"], r["logloss"], r["epochs"], r["n_train"]) for r in decay if r["config"] == "ml1m_u80"}
require(baseline_window and baseline_window == baseline_decay, "Full-history aliases differ")
print("Baseline aliases match exactly per seed: ml1m_w08 / ml1m_u80")
configurations = sorted({(r["train_start_frac"], r["train_end_frac"], r["config"]) for r in window},
                        key=lambda v: (v[1]-v[0],v[0],v[1]))
fig, ax = plt.subplots(figsize=(6.55, 2.39), layout="constrained")
windows = []
for y,(start,end,config) in enumerate(configurations):
    require(0 <= start < end <= .8, "Unexpected window bounds")
    label = f"{start:.0%}–{end:.0%}"
    windows.append((label,[r for r in window if r["config"]==config]))
    ax.barh(y,1,color=GRAY,height=.55)
    for left,right,color,key in [(start,end,MASK,"训练"),(.8,.9,TRIM,"验证"),(.9,1,COMBO,"测试")]:
        ax.barh(y,right-left,left=left,color=color,height=.55,label=key if y == 0 else None)
    ax.text((start+end)/2,y,f'{windows[-1][1][0]["n_train"]:,}', ha="center",va="center",color="white",fontsize=7.9)

ax.set(yticks=range(len(windows)),yticklabels=[name for name,_ in windows],xlim=(0,1),
       xlabel="按时间排序后的样本分位")
ax.set_xticks([0,.2,.4,.6,.8,1])
ax.xaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=0))
ax.invert_yaxis()
ax.legend(handles=[Rectangle((0,0),1,1,color=color,label=label)
                   for label,color in [("训练",MASK),("验证",TRIM),("测试",COMBO),("未使用",GRAY)]],
          ncols=4, frameon=False, loc="lower center", bbox_to_anchor=(.5,1.01))
save(fig, "temporal_window")

fig, (ax,bx) = plt.subplots(1,2,figsize=(6.55, 2.88),layout="constrained")
keys = sorted({r["decay_lambda"] for r in decay},key=lambda x: -1 if x=="boot" else x)
keys = [0.0, "boot"] + [key for key in keys if key not in (0.0,"boot")]
labels = ["全历史\n等权","等权\n重采样"] + [f"$\\lambda={key:g}$" for key in keys[2:]]
colors = [BASE,TRIM,MASK,COMBO][:len(keys)]
ranks=[i/200 for i in range(201)]
# tools/build_ml1m_decay.py: a = arange(m) / max(m-1,1); sampling p = exp(lambda*a)/sum(w).
for key,color in zip(keys,colors):
    if key != "boot":
        ax.plot(ranks,[math.exp(key*a) for a in ranks],color=color,lw=1.25,label=f"$\\lambda={key:g}$")
ax.set(xlabel="归一化时间秩（早 → 近）",ylabel="未归一化权重 $w$",
       title="(a) 指数采样权重")
ax.legend(frameon=False,loc="upper left",ncols=1)
grid(ax)
groups=[(name,rows) for name,(_,rows) in zip(labels,group_rows(decay,"decay_lambda",keys))]
full_count=groups[0][1][0]["n_train"]
for x,((label,rows),color) in enumerate(zip(groups,colors)):
    require(len({r["n_train"] for r in rows})==1,f"Coverage count differs across exported rows: {label}")
    count=rows[0]["n_train"]
    pct=100*count/full_count
    approximate="约 " if keys[x]=="boot" else ""
    bx.bar(x,pct,width=.62,color=color,alpha=.82)
    percent = f"{approximate}{pct:.0f}%" if approximate else f"{pct:.1f}%"
    bx.text(x,pct+2,f"{percent}\n{count:,}",ha="center",va="bottom",fontsize=7.7)
bx.set(ylim=(0,122),xticks=range(len(groups)),xticklabels=labels,ylabel="不同样本覆盖率",title="(b) 不同样本覆盖率")
bx.yaxis.set_major_formatter(PercentFormatter(xmax=100,decimals=0))
grid(bx)
save(fig,"time_decay")

profits=sorted(data["decision_profit"],key=lambda r:r["rho"])
unique(profits,"rho")
for r in profits:
    require(math.isclose(r["diff"],r["calib_profit"]-r["raw_profit"],abs_tol=.01),"Inconsistent profit difference")
    require(r["diff_ci_low"] <= r["diff_ci_high"],"Reversed confidence interval")
rho=[r["rho"] for r in profits]
fig,(ax,bx)=plt.subplots(1,2,figsize=(6.55, 3.16),layout="constrained")
for key,label,col,marker,style in [("raw_profit","校准前",BASE,"o","--"),("calib_profit","Beta 校准后",BETA,"s","-")]:
    ax.plot(rho,[r[key]/1000 for r in profits],color=col,marker=marker,linestyle=style,markersize=3,lw=1,label=label)
ax.set(title="(a) 累计离线收益",ylabel="离线收益（千投放成本单位）")
ax.legend(frameon=False)
for r in profits:
    x=r["rho"]; lo=r["diff_ci_low"]/1000; hi=r["diff_ci_high"]/1000
    col=BETA if lo>0 or hi<0 else BASE
    bx.vlines(x,lo,hi,color=col,lw=1)
    bx.hlines([lo,hi],x-6,x+6,color=col,lw=.85)
    bx.plot(x,r["diff"]/1000,marker="o",markersize=3.1,markerfacecolor=col if lo>0 or hi<0 else "white",
            markeredgecolor=col)
bx.axhline(0,color=BASE,linestyle="--",lw=.75)
bx.set(title="(b) 收益差及 95% 置信区间",ylabel="离线收益差（千投放成本单位）")
for panel in (ax,bx):
    panel.set_xlabel("点击价值 / 投放成本 $\\rho$")
    panel.set_xticks(rho)
    grid(panel)
save(fig,"decision_profit")

stability=data["seed_stability"]
full=[r for r in stability if r["seed"] is not None]
subset=[r for r in stability if r["seed"] is None]
unique(full,"model","seed")
unique(subset,"model")
pairs={name:{r["seed"]:r for r in rows} for name,rows in group_rows(full,"model",("clean_base","clean_drop"))}
seeds=sorted(pairs["clean_base"])
require(len(seeds)==5 and set(seeds)==set(pairs["clean_drop"]),"Expected five matched seeds")
subset_names={"single_mean":"单模型\n均值","ensemble2_mean":"2 种子","ensemble3_mean":"3 种子","ensemble5":"5 种子"}
require({r["model"] for r in subset}==set(subset_names),"Unexpected 800k subset rows")
fig,(ax,bx,cx)=plt.subplots(1,3,figsize=(6.55, 3.5),layout="constrained")
for panel,metric,title in [(ax,"auc","(a) 全量 AUC"),(bx,"logloss","(b) 全量 LogLoss")]:
    for seed in seeds:
        vals=[pairs[model][seed][metric] for model in pairs]
        require(all(v is not None for v in vals),"Missing paired metric")
        panel.plot([0,1],vals,color="#ABB9C5",lw=.7,zorder=1)
        panel.scatter([0,1],vals,color=[BASE,MASK],s=14,zorder=2)
    for x,model in enumerate(pairs):
        avg=statistics.mean(pairs[model][seed][metric] for seed in seeds)
        panel.hlines(avg,x-.17,x+.17,color="#223441",linewidth=1.7,zorder=3)
    panel.set(title=title,xlim=(-.28,1.28),ylabel="测试 AUC" if metric=="auc" else "测试 LogLoss")
    panel.set_xticks([0,1],["原始 FCN","分阶段\n遮蔽"])
    panel.ticklabel_format(axis="y",useOffset=False)
    panel.yaxis.set_major_locator(MaxNLocator(nbins=5))
    grid(panel)
subvals=[next(r["auc"] for r in subset if r["model"]==name) for name in subset_names]
cx.scatter(range(len(subvals)),subvals,color=[BASE]+[COMBO]*(len(subvals)-1),s=24)
cx.axhline(subvals[0],color=BASE,linestyle="--",lw=.65)
cx.set(title="(c) 80 万子集 AUC",xlim=(-.35,len(subvals)-.65),ylabel="测试 AUC")
cx.set_xticks(range(len(subvals)),list(subset_names.values()),rotation=32,ha="right")
cx.ticklabel_format(axis="y",useOffset=False)
grid(cx)
save(fig,"seed_stability")

group=data["group_performance"]
unique(group,"field","segment")
dimensions=list(dict.fromkeys(r["field"] for r in group))
require(len(dimensions)==4 and len(group)==19,"Unexpected group coverage")
require(all(r["n"]>=50000 and 0<r["n_pos"]<r["n"] and
            abs(r["ctr_pct"]-100*r["n_pos"]/r["n"])<.000051 for r in group),"Invalid group sample counts or CTR")
pooled = pairs["clean_base"][2024]["auc"]
require(all(abs(r["auc"]-r["auc_gap_vs_overall"]-pooled)<1.1e-6 for r in group),
        "Inconsistent overall AUC beyond export precision")
fig=plt.figure(figsize=(6.55, 5.42),layout="constrained")
gs=fig.add_gridspec(2,4,width_ratios=(2.2,1.45,2.2,1.45))
for idx,(dimension,rows) in enumerate(group_rows(group,"field",dimensions)):
    row,col=divmod(idx,2)
    ax=fig.add_subplot(gs[row,2*col])
    note=fig.add_subplot(gs[row,2*col+1],sharey=ax)
    rows=sorted(rows,key=lambda r:r["auc"],reverse=True)
    ax.axvline(pooled,linestyle="--",color="#97A8B6",lw=.7)
    ax.scatter([r["auc"] for r in rows],range(len(rows)),color=BASE,s=19,zorder=3)
    ax.set(yticks=range(len(rows)),yticklabels=[r["segment"] for r in rows],xlim=(.55,.86),
           ylim=(len(rows)-.53,-.47),title=f"({chr(97+idx)}) {dimension}",xlabel="组内 AUC")
    ax.set_xticks([.6,.7,.8])
    note.set(xlim=(0,1),title="样本量 · CTR")
    note.title.set_fontsize(6.6)
    note.axis("off")
    for y,r in enumerate(rows):
        note.text(0,y,f'{r["n"]/10000:.1f} 万 · {r["ctr_pct"]:.4f}%',ha="left",va="center",fontsize=7.0)
    grid(ax,"x")
save(fig,"group_performance")

def scene_box(ax,x,y,w,h,text,fill=PALE_BLUE):
    ax.add_patch(Rectangle((x,y),w,h,facecolor=fill,edgecolor="#8495A3",linewidth=.7))
    ax.text(x+w/2,y+h/2,text,ha="center",va="center",fontsize=8.6,linespacing=1.4)

def arrow(ax,start,end):
    ax.add_patch(FancyArrowPatch(start,end,arrowstyle="-|>",mutation_scale=9,
                                linewidth=.75,color="#445967",shrinkA=0,shrinkB=0))

def scene():
    fig,ax=plt.subplots(figsize=(6.55, 2.8),layout="constrained")
    ax.set(xlim=(0,14),ylim=(0,5.7))
    ax.axis("off")
    return fig,ax

fig,ax=plt.subplots(figsize=(6.55, 3.64),layout="constrained")
ax.set(xlim=(0,14),ylim=(0,8))
ax.axis("off")
scene_box(ax,.59,6.78,3.35,.78,"广告请求")
scene_box(ax,5.33,6.78,3.35,.78,"上游特征获取")
scene_box(ax,10.07,6.78,3.35,.78,"可能出现超时或故障",PALE_ORANGE)
arrow(ax,(3.94,7.17),(5.33,7.17))
arrow(ax,(8.68,7.17),(10.07,7.17))
ax.plot([7,7],[6.78,6.42],color="#445967",lw=.75)
ax.plot([2.26,11.74],[6.42,6.42],color="#445967",lw=.75)
titles = ("(a) 正常输入", "(b) 整列缺失", "(c) 样本级随机缺失")
masks = (set(), {(row,1) for row in range(5)}, {(0,2),(1,0),(2,3),(3,1),(4,0),(4,2)})
for x,title,mask in zip((2.26,7,11.74),titles,masks):
    arrow(ax,(x,6.42),(x,6.03))
    ax.text(x,5.76,title,ha="center",va="center",fontsize=9.6)
    for col in range(4):
        cell_x=x-1.35+.70*col
        ax.text(cell_x+.27,5.20,f"$F_{col+1}$",ha="center",va="center")
        for row in range(5):
            shade="#E8BC9F" if (row,col) in mask else "#AECAE1"
            ax.add_patch(Rectangle((cell_x,4.42-.54*row),.54,.43,facecolor=shade,
                                   edgecolor="#8DA3B5",linewidth=.38))
    arrow(ax,(x,2.16),(x,1.76))
    scene_box(ax,x-1.42,1.09,2.84,.67,"FCN 预测",PALE_GREEN)
for x,color,label in [(4.15,"#AECAE1","有效字段"),(7.57,"#E8BC9F","缺失 / OOV")]:
    ax.add_patch(Rectangle((x,.30),.39,.31,facecolor=color,edgecolor="#8DA3B5",linewidth=.38))
    ax.text(x+.54,.455,label,va="center",fontsize=8.5)
save(fig,"scene_missing_features")

cold=data["coldstart_summary"]
unique(cold,"field")
require(all(0 < r["oov_pct"] < 100 for r in cold),"Invalid OOV fraction")
fig,(ax,bx)=plt.subplots(2,1,figsize=(6.55, 5.14),height_ratios=(1,1.1),layout="constrained")
ax.set(xlim=(0,14),ylim=(0,4.15),title="(a) 未见与低频取值的编码方式")
ax.axis("off")
scene_box(ax,.25,1.58,3.48,.86,"训练中未见或低频")
scene_box(ax,5.17,2.71,3.42,.75,"基线：单一 OOV",PALE_ORANGE)
scene_box(ax,5.17,.56,3.42,.75,"哈希：按取值分桶",PALE_GREEN)
scene_box(ax,10.02,2.71,3.66,.75,"共享一个嵌入",PALE_ORANGE)
scene_box(ax,10.02,.56,3.66,.75,"同桶共享嵌入",PALE_GREEN)
for start,end in [((3.73,2.01),(5.17,3.085)),((3.73,2.01),(5.17,.935)),
                  ((8.59,3.085),(10.02,3.085)),((8.59,.935),(10.02,.935))]:
    arrow(ax,start,end)
for y,r in enumerate(cold):
    left,right=r["auc_oov"],r["auc_other"]
    bx.hlines(y,min(left,right),max(left,right),color="#A2B3BE",lw=1.2)
    for value,color,marker,label,dy in [(left,TRIM,"o","OOV 子集",6),(right,BASE,"s","其余样本",-8)]:
        bx.scatter(value,y,color=color,marker=marker,s=23,label=label if y==0 else None,zorder=3)
        bx.annotate(f"{value:.3f}",(value,y),xytext=(0,dy),textcoords="offset points",
                    ha="center",va="bottom" if dy>0 else "top",fontsize=7.9,color=color)
bx.set(yticks=range(len(cold)),yticklabels=[f'{r["field"]}（OOV {r["oov_pct"]:.2f}%）' for r in cold],
       xlim=(.57,.83),ylim=(len(cold)-.38,-.57),xlabel="测试 AUC",title="(b) OOV 子集与其余样本的 AUC")
bx.legend(loc="lower left",frameon=False,ncol=2)
grid(bx,"x")
save(fig,"coldstart_performance")

fig,ax=scene()
for box in [(0.10,2.41,1.76,1,"广告候选\n样本",PALE_BLUE),(2.21,2.41,2.06,1,"FCN 预测\n$\\hat p$",PALE_BLUE),
            (4.65,2.41,2.05,1,"Beta 校准\n$\\tilde p$",PALE_PURPLE),(7.09,2.41,2.18,1,"阈值判断\n$\\tilde p>1/\\rho$",PALE_ORANGE),
            (9.83,3.52,1.30,.83,"投放",PALE_GREEN),(9.83,1.47,1.30,.83,"不投放",GRAY),
            (11.69,2.41,2.13,1,"离线收益\n评价",PALE_GREEN)]:
    scene_box(ax,*box)
for a,b in [((1.86,2.91),(2.21,2.91)),((4.27,2.91),(4.65,2.91)),((6.70,2.91),(7.09,2.91)),
            ((9.27,2.91),(9.83,3.94)),((9.27,2.91),(9.83,1.88)),((11.13,3.94),(11.69,3.18)),
            ((11.13,1.88),(11.69,2.65))]:
    arrow(ax,a,b)
ax.text(7,5.18,"基于预测点击概率的阈值决策示意",ha="center")
ax.text(7,.66,r"$\rho=$ 点击价值 / 投放成本。投放时按 $\rho y-1$ 计收益，未投放时计 0。",ha="center")
save(fig,"scene_ad_decision")
