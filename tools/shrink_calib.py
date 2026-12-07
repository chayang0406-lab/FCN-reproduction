"""收缩式分段校准：稀疏段借用全局信息。

问题：长尾段的校准误差远大于头部（ML-1M user_id 上 10.9 倍），
但直接给尾段单独拟合校准器会过拟合（尾桶样本太少）。

方法（经验贝叶斯式收缩）：
  段内校准器 g_b 与全局校准器 g_g 的概率做加权：
      p_cal = w·g_b(p) + (1−w)·g_g(p),   w = n_b / (n_b + k)
  k 为收缩强度，在留出集上按 NLL 选。k→∞ 退化为全局，k→0 退化为分段。
"""
import argparse, json, os, sys
import numpy as np, pandas as pd, torch
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from fuxictr.utils import load_config
from fuxictr.features import FeatureMap
from fuxictr.pytorch.dataloaders import H5DataLoader

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True); ap.add_argument("--expid", required=True)
ap.add_argument("--repo", required=True); ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--field", required=True); ap.add_argument("--train-batches", type=int, default=400)
ap.add_argument("--bins", type=int, default=10)
ap.add_argument("--ks", default="1e2,1e3,1e4,1e5")
a = ap.parse_args()
sys.path.insert(0, a.repo)
import src as model_zoo
params = load_config(a.config, a.expid); params["gpu"] = a.gpu
d = os.path.join(params["data_root"], params["dataset_id"])
fm = FeatureMap(params["dataset_id"], d); fm.load(os.path.join(d, "feature_map.json"), params)
model = getattr(model_zoo, params["model"])(fm, **params)
model.load_weights(os.path.join(params["model_root"], params["dataset_id"], a.expid + ".model"))
model.eval(); model.testing = True
col = fm.get_column_index(a.field)

def collect(stage, mb=0):
    if stage == "train": gen, _ = H5DataLoader(fm, stage="train", **params).make_iterator()
    elif stage == "valid": _, gen = H5DataLoader(fm, stage="train", **params).make_iterator()
    else: gen = H5DataLoader(fm, stage="test", **params).make_iterator()
    P, Y, G = [], [], []
    with torch.no_grad():
        for i, b in enumerate(gen):
            if mb and i >= mb: break
            o = model.forward(b)
            P.append(o["y_pred"].cpu().numpy().ravel()); Y.append(model.get_labels(b).cpu().numpy().ravel())
            G.append(b[:, col].cpu().numpy().astype("int64"))
    return (np.concatenate(P).astype(np.float64), np.concatenate(Y).astype(np.float64), np.concatenate(G))

def lg(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1-1e-12); return np.log(p/(1-p))
sg = lambda z: 1/(1+np.exp(-np.clip(z, -30, 30)))
def nll(q, y):
    q = np.asarray(q, dtype=np.float64)
    return -np.mean(y*np.log(np.clip(q,1e-12,1.0)) + (1-y)*np.log(np.clip(1-q,1e-12,1.0)))
def ece(prob, y, nb):
    o = np.argsort(prob, kind="stable"); e = 0.0
    for idx in np.array_split(o, nb):
        if len(idx): e += len(idx)/len(prob)*abs(float(y[idx].mean())-float(prob[idx].mean()))
    return float(e)
iso = lambda p_, y_: IsotonicRegression(out_of_bounds="clip", y_min=1e-7, y_max=1-1e-7).fit(p_, y_)
cl = lambda v: np.clip(v, 1e-7, 1-1e-7)

_, _, g_tr = collect("train", a.train_batches)
cnt = pd.Series(g_tr).value_counts()
freq = lambda g: pd.Series(g).map(cnt).fillna(0).astype(int).values

p_v, y_v, g_v = collect("valid"); p_t, y_t, g_t = collect("test")
f_v, f_t = freq(g_v), freq(g_t)
BUCKETS = [("1", 1, 1), ("2-5", 2, 5), ("6-20", 6, 20), ("21-100", 21, 100), ("101+", 101, 10**9)]
bm = lambda f, lo, hi: (f >= lo) & (f <= hi)

g_glob = iso(p_v, y_v)
qg_v = cl(g_glob.predict(p_v)); qg_t = cl(g_glob.predict(p_t))
# 段内校准器
seg = {}
for name, lo, hi in BUCKETS:
    mv = bm(f_v, lo, hi)
    if mv.sum() < 200: continue
    gb = iso(p_v[mv], y_v[mv])
    seg[name] = (gb, int(mv.sum()))

print("字段 %s | 段数 %d" % (a.field, len(seg)))
res = {}
for k in [float(x) for x in a.ks.split(",")]:
    q_t = qg_t.copy(); q_v = qg_v.copy()
    for name, (gb, nb_) in seg.items():
        w = nb_/(nb_ + k)
        mv = bm(f_v, *[x for x in BUCKETS if x[0]==name][0][1:])
        q_v[mv] = w*cl(gb.predict(p_v[mv])) + (1-w)*qg_v[mv]
        mt = bm(f_t, *[x for x in BUCKETS if x[0]==name][0][1:])
        q_t[mt] = w*cl(gb.predict(p_t[mt])) + (1-w)*qg_t[mt]
    res[k] = {"overall": ece(q_t, y_t, a.bins), "nll_v": nll(q_v, y_v),
              "buckets": {name: ece(q_t[bm(f_t,*[x for x in BUCKETS if x[0]==name][0][1:])],
                                   y_t[bm(f_t,*[x for x in BUCKETS if x[0]==name][0][1:])], a.bins)
                          for name in seg}}
best_k = min(res, key=lambda k: res[k]["nll_v"])
print("%-10s %-11s %-11s %s" % ("k", "整体ECE", "holdout NLL", "  ".join(seg.keys())))
print("%-10s %-11.5f %-11.5f" % ("全局", ece(qg_t, y_t, a.bins), nll(qg_v, y_v)))
for k in sorted(res):
    r = res[k]
    tag = "  ← 选中" if k == best_k else ""
    print("%-10.0f %-11.5f %-11.5f %s%s" % (k, r["overall"], r["nll_v"],
          "  ".join("%.4f" % r["buckets"][n] for n in seg), tag))
print("%-10s %-11.5f" % ("原始", ece(p_t, y_t, a.bins)))
os.makedirs("results", exist_ok=True)
json.dump({"expid": a.expid, "field": a.field, "res": {str(k): v for k, v in res.items()}, "best_k": best_k},
          open(f"results/shrink_{a.expid}_{a.field}.json","w"), indent=2)
