"""频次分桶校准：针对"长尾样本校准误差显著更大"的问题。

动机：全局校准器由头部样本主导（ML-1M 上 92% 样本落在最高频次桶），
尾部样本的偏差被平均掉。按训练频次分桶、每桶单独校准，
可以在不增加模型的前提下照顾尾部。

频次来自训练集（部署时可用查找表），在 valid 上拟合、test 上评估。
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
ap.add_argument("--field", required=True)
ap.add_argument("--train-batches", type=int, default=400)
ap.add_argument("--bins", type=int, default=10)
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
def fit_temp(p_, y_):
    return float(np.exp(minimize_scalar(lambda lt: nll(sg(lg(p_)/np.exp(lt)), y_),
                                        bounds=(-1.5,1.5), method="bounded").x))

_, _, g_tr = collect("train", a.train_batches)
cnt = pd.Series(g_tr).value_counts()
def freq_of(g):
    return pd.Series(g).map(cnt).fillna(0).astype(int).values

p_v, y_v, g_v = collect("valid"); p_t, y_t, g_t = collect("test")
f_v, f_t = freq_of(g_v), freq_of(g_t)
print("字段 %s | valid %d | test %d" % (a.field, len(y_v), len(y_t)))

BUCKETS = [("1", 1, 1), ("2-5", 2, 5), ("6-20", 6, 20), ("21-100", 21, 100), ("101+", 101, 10**9)]
def bucket_mask(f, lo, hi): return (f >= lo) & (f <= hi)

# 全局校准器
T_glob = fit_temp(p_v, y_v); g_glob = iso(p_v, y_v)
q_temp_g = sg(lg(p_t)/T_glob)
q_iso_g = cl(g_glob.predict(p_t))

# 分桶校准器
q_temp_b = np.empty_like(p_t); q_iso_b = np.empty_like(p_t)
for name, lo, hi in BUCKETS:
    mv = bucket_mask(f_v, lo, hi); mt = bucket_mask(f_t, lo, hi)
    if mt.sum() == 0: continue
    if mv.sum() < 500:                      # 数据太少则回退到全局
        q_temp_b[mt] = q_temp_g[mt]; q_iso_b[mt] = q_iso_g[mt]; continue
    Tb = fit_temp(p_v[mv], y_v[mv]); gb = iso(p_v[mv], y_v[mv])
    q_temp_b[mt] = sg(lg(p_t[mt])/Tb); q_iso_b[mt] = cl(gb.predict(p_t[mt]))

out = {"expid": a.expid, "field": a.field, "rows": {}}
print("%-9s %-9s %-11s %-11s %-11s %-11s" % ("频次桶","样本","原始","温度(全局)","温度(分桶)","等渗(分桶)"))
for name, lo, hi in BUCKETS:
    mt = bucket_mask(f_t, lo, hi)
    if mt.sum() < 100: continue
    r = {"n": int(mt.sum()),
         "raw": ece(p_t[mt], y_t[mt], a.bins),
         "temp_glob": ece(q_temp_g[mt], y_t[mt], a.bins),
         "temp_bucket": ece(q_temp_b[mt], y_t[mt], a.bins),
         "iso_bucket": ece(q_iso_b[mt], y_t[mt], a.bins)}
    out["rows"][name] = r
    print("%-9s %-9d %-11.5f %-11.5f %-11.5f %-11.5f" % (
        name, r["n"], r["raw"], r["temp_glob"], r["temp_bucket"], r["iso_bucket"]))
out["overall"] = {"raw": ece(p_t, y_t, a.bins), "temp_glob": ece(q_temp_g, y_t, a.bins),
                  "temp_bucket": ece(q_temp_b, y_t, a.bins), "iso_glob": ece(q_iso_g, y_t, a.bins),
                  "iso_bucket": ece(q_iso_b, y_t, a.bins)}
o = out["overall"]
print("%-9s %-9d %-11.5f %-11.5f %-11.5f %-11.5f" % ("整体", len(y_t), o["raw"], o["temp_glob"], o["temp_bucket"], o["iso_bucket"]))
os.makedirs("results", exist_ok=True)
json.dump(out, open(f"results/freqcalib_{a.expid}_{a.field}.json","w"), indent=2)
