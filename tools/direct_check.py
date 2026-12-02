"""直接验证协议：把留出集切两半，一半拟合校准器、另一半测 ECE。

取代"噪声下限比值"作为是否校准的判据——因为比值无法区分
"超出噪声的部分是系统性偏差还是噪声"。
"""
import argparse, json, os, sys
import numpy as np, torch
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from fuxictr.utils import load_config
from fuxictr.features import FeatureMap
from fuxictr.pytorch.dataloaders import H5DataLoader

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True); ap.add_argument("--expid", required=True)
ap.add_argument("--repo", required=True); ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--fit-stage", default="valid"); ap.add_argument("--max-batches", type=int, default=0)
ap.add_argument("--repeats", type=int, default=5); ap.add_argument("--bins", type=int, default=20)
a = ap.parse_args()
sys.path.insert(0, a.repo)
import src as model_zoo
params = load_config(a.config, a.expid); params["gpu"] = a.gpu
d = os.path.join(params["data_root"], params["dataset_id"])
fm = FeatureMap(params["dataset_id"], d); fm.load(os.path.join(d, "feature_map.json"), params)
model = getattr(model_zoo, params["model"])(fm, **params)
model.load_weights(os.path.join(params["model_root"], params["dataset_id"], a.expid + ".model"))
model.eval(); model.testing = True

def collect(stage, mb=0):
    if stage == "valid": _, gen = H5DataLoader(fm, stage="train", **params).make_iterator()
    elif stage == "train": gen, _ = H5DataLoader(fm, stage="train", **params).make_iterator()
    else: gen = H5DataLoader(fm, stage="test", **params).make_iterator()
    PD, PS, P, Y = [], [], [], []
    with torch.no_grad():
        for i, b in enumerate(gen):
            if mb and i >= mb: break
            o = model.forward(b)
            PD.append(o["y_d"].cpu().numpy().ravel()); PS.append(o["y_s"].cpu().numpy().ravel())
            P.append(o["y_pred"].cpu().numpy().ravel()); Y.append(model.get_labels(b).cpu().numpy().ravel())
    c = lambda L: np.concatenate(L).astype(np.float64)
    return c(PD), c(PS), c(P), c(Y)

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

pd_f, ps_f, p_f, y_f = collect(a.fit_stage, a.max_batches)
pd_t, ps_t, p_t, y_t = collect("test")
n = len(y_f)
raws, cals = [], []
for r in range(a.repeats):
    rng = np.random.default_rng(400 + r)
    idx = rng.permutation(n); A, B = idx[:n//2], idx[n//2:]
    g = iso(p_f[A], y_f[A])
    q = np.clip(g.predict(p_f[B]), 1e-7, 1-1e-7)
    raws.append(ece(p_f[B], y_f[B], a.bins)); cals.append(ece(q, y_f[B], a.bins))
raw_m, cal_m = float(np.mean(raws)), float(np.mean(cals))
print("直接验证（%d 次对半切分）" % a.repeats)
print("  留出集上：未校准 %.6f → 校准后 %.6f  (%+.1f%%)" % (raw_m, cal_m, (cal_m-raw_m)/raw_m*100))
print("  → 结论：%s" % ("值得校准" if cal_m < raw_m else "不值得校准"))
# 再在测试集上验证预测是否正确
g = iso(p_f, y_f); q_t = np.clip(g.predict(p_t), 1e-7, 1-1e-7)
rt, ct = ece(p_t, y_t, a.bins), ece(q_t, y_t, a.bins)
print("  测试集上：未校准 %.6f → 校准后 %.6f  (%+.1f%%)" % (rt, ct, (ct-rt)/rt*100))
print("  预测%s" % ("正确" if (cal_m < raw_m) == (ct < rt) else "错误"))
json.dump({"raw_holdout": raw_m, "cal_holdout": cal_m, "raw_test": rt, "cal_test": ct},
          open(f"results/direct_{a.expid}.json","w"), indent=2)
