"""时序漂移下的分段校准：检验"跨段尺度失配"机制是否具有一般性。

用"该物料是否在训练集中出现过"作为分段键（seen / unseen），
比较全局校准与分段校准对 ECE 与 AUC 的影响。
"""
import argparse, json, os, sys
import numpy as np, pandas as pd, torch
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
from fuxictr.utils import load_config
from fuxictr.features import FeatureMap
from fuxictr.pytorch.dataloaders import H5DataLoader

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True); ap.add_argument("--expid", required=True)
ap.add_argument("--repo", required=True); ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--key", default="movie_id"); ap.add_argument("--bins", type=int, default=10)
a = ap.parse_args()
sys.path.insert(0, a.repo)
import src as model_zoo
params = load_config(a.config, a.expid); params["gpu"] = a.gpu
d = os.path.join(params["data_root"], params["dataset_id"])
fm = FeatureMap(params["dataset_id"], d); fm.load(os.path.join(d, "feature_map.json"), params)
model = getattr(model_zoo, params["model"])(fm, **params)
model.load_weights(os.path.join(params["model_root"], params["dataset_id"], a.expid + ".model"))
model.eval(); model.testing = True
col = fm.get_column_index(a.key)

def collect(stage):
    if stage == "valid": _, gen = H5DataLoader(fm, stage="train", **params).make_iterator()
    elif stage == "train": gen, _ = H5DataLoader(fm, stage="train", **params).make_iterator()
    else: gen = H5DataLoader(fm, stage="test", **params).make_iterator()
    P, Y, G = [], [], []
    with torch.no_grad():
        for b in gen:
            o = model.forward(b)
            P.append(o["y_pred"].cpu().numpy().ravel()); Y.append(model.get_labels(b).cpu().numpy().ravel())
            G.append(b[:, col].cpu().numpy().astype("int64"))
    c = lambda L: np.concatenate(L).astype(np.float64)
    return c(P), c(Y), c(G)

def ece(prob, y, nb):
    o = np.argsort(prob, kind="stable"); e = 0.0
    for idx in np.array_split(o, nb):
        if len(idx): e += len(idx)/len(prob)*abs(float(y[idx].mean())-float(prob[idx].mean()))
    return float(e)
iso = lambda p_, y_: IsotonicRegression(out_of_bounds="clip", y_min=1e-7, y_max=1-1e-7).fit(p_, y_)
cl = lambda v: np.clip(v, 1e-7, 1-1e-7)

_, _, g_tr = collect("train")
seen = set(pd.Series(g_tr).unique().tolist())
p_v, y_v, g_v = collect("valid"); p_t, y_t, g_t = collect("test")
sv_v = np.array([g in seen for g in g_v]); sv_t = np.array([g in seen for g in g_t])
print("测试集：见过 %d (%.1f%%) / 未见过 %d (%.1f%%)" % (
    sv_t.sum(), sv_t.mean()*100, (~sv_t).sum(), (1-sv_t.mean())*100))
print("基准率：见过 %.4f | 未见过 %.4f" % (y_t[sv_t].mean(), y_t[~sv_t].mean()))
print("预测均值：见过 %.4f | 未见过 %.4f" % (p_t[sv_t].mean(), p_t[~sv_t].mean()))

rows = {}
def add(n, q):
    rows[n] = {"ece": ece(q, y_t, a.bins), "auc": float(roc_auc_score(y_t, q)), "mean": float(q.mean())}
add("原始", p_t)
g = iso(p_v, y_v); add("全局等渗", cl(g.predict(p_t)))
q_seg = cl(g.predict(p_t)).copy()  # 默认回退到全局
for flag in (True, False):
    mv, mt = sv_v == flag, sv_t == flag
    if mv.sum() > 200:
        gi = iso(p_v[mv], y_v[mv]); q_seg[mt] = cl(gi.predict(p_t[mt]))
add("分段等渗（见过/未见过）", q_seg)
print("\n%-24s %-10s %-10s %-10s" % ("方法", "ECE", "AUC", "预测均值"))
for k, v in rows.items():
    print("%-24s %-10.5f %-10.5f %-10.5f" % (k, v["ece"], v["auc"], v["mean"]))
print("\n分段 − 全局：ΔECE %+.5f | ΔAUC %+.6f" % (
    rows["分段等渗（见过/未见过）"]["ece"] - rows["全局等渗"]["ece"],
    rows["分段等渗（见过/未见过）"]["auc"] - rows["全局等渗"]["auc"]))
os.makedirs("results", exist_ok=True)
json.dump(rows, open(f"results/tempseg_{a.expid}.json","w"), indent=2)
