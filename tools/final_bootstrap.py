"""最终方法的配对自举：mix_bic vs BIC-T vs 温度缩放（完整测试集）。"""
import argparse, json, os, sys
import numpy as np, torch
from scipy.optimize import minimize_scalar
from scipy.stats import wilcoxon
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
from fuxictr.utils import load_config
from fuxictr.features import FeatureMap
from fuxictr.pytorch.dataloaders import H5DataLoader

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True); ap.add_argument("--expid", required=True)
ap.add_argument("--repo", required=True); ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--repeats", type=int, default=10); ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--bins", type=int, default=20)
a = ap.parse_args()
sys.path.insert(0, a.repo)
import src as model_zoo
params = load_config(a.config, a.expid); params["gpu"] = a.gpu
d = os.path.join(params["data_root"], params["dataset_id"])
fm = FeatureMap(params["dataset_id"], d); fm.load(os.path.join(d, "feature_map.json"), params)
model = getattr(model_zoo, params["model"])(fm, **params)
model.load_weights(os.path.join(params["model_root"], params["dataset_id"], a.expid + ".model"))
model.eval(); model.testing = True

def collect(stage):
    if stage == "valid": _, gen = H5DataLoader(fm, stage="train", **params).make_iterator()
    else: gen = H5DataLoader(fm, stage="test", **params).make_iterator()
    PD, PS, P, Y = [], [], [], []
    with torch.no_grad():
        for b in gen:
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
def fit_cal(pd_, ps_, pf_, y_):
    T = float(np.exp(minimize_scalar(lambda lt: nll(sg(lg(pf_)/np.exp(lt)), y_),
                                     bounds=(-1.5,1.5), method="bounded").x))
    gi = iso(pf_, y_); gd = iso(pd_, y_); gs = iso(ps_, y_)
    c = 0.5*cl(gd.predict(pd_)) + 0.5*cl(gs.predict(ps_))
    Tb = float(np.exp(minimize_scalar(lambda lt: nll(sg(lg(c)/np.exp(lt)), y_),
                                      bounds=(-1.5,1.5), method="bounded").x))
    return T, gi, gd, gs, Tb
def zs(cal, pd_, ps_, pf_):
    T, gi, gd, gs, Tb = cal
    return (lg(pf_)/T, lg(cl(gi.predict(pf_))),
            lg(0.5*cl(gd.predict(pd_)) + 0.5*cl(gs.predict(ps_)))/Tb)

pd_f, ps_f, p_f, y_f = collect("valid"); pd_t, ps_t, p_t, y_t = collect("test")
GRID = np.arange(0, 1.0001, 0.05)
n = len(y_f); rows = []
for r in range(a.repeats):
    rng = np.random.default_rng(300 + r)
    idx = rng.integers(0, n, size=n)
    perm = np.random.default_rng(11 + r).permutation(n); parts = np.array_split(perm, a.folds)
    lams = []
    for k in range(a.folds):
        te = idx[parts[k]]; tr = idx[np.concatenate([parts[j] for j in range(a.folds) if j != k])]
        cal = fit_cal(pd_f[tr], ps_f[tr], p_f[tr], y_f[tr])
        zt, _, zb = zs(cal, pd_f[te], ps_f[te], p_f[te])
        vals = [nll(sg((1-L)*zt + L*zb), y_f[te]) for L in GRID]
        lams.append(float(GRID[int(np.argmin(vals))]))
    lam = float(np.mean(lams))
    cal = fit_cal(pd_f[idx], ps_f[idx], p_f[idx], y_f[idx])
    zt, zi, zb = zs(cal, pd_t, ps_t, p_t)
    rows.append({"temp": ece(sg(zt), y_t, a.bins), "bic": ece(sg(zb), y_t, a.bins),
                 "mix": ece(sg((1-lam)*zt + lam*zb), y_t, a.bins), "lam": lam,
                 "auc_mix": float(roc_auc_score(y_t, sg((1-lam)*zt + lam*zb)))})
mix = np.array([r["mix"] for r in rows]); bic = np.array([r["bic"] for r in rows])
tmp = np.array([r["temp"] for r in rows])
print("配对自举 %d 轮（完整测试集）" % a.repeats)
print("  温度   %.6f ± %.6f" % (tmp.mean(), tmp.std()))
print("  BIC-T  %.6f ± %.6f" % (bic.mean(), bic.std()))
print("  最终   %.6f ± %.6f  (λ 均值 %.3f)" % (mix.mean(), mix.std(), np.mean([r["lam"] for r in rows])))
print("  BIC-T − 最终 = %.6f ± %.6f, Wilcoxon p = %.4f" % (
    (bic-mix).mean(), (bic-mix).std(), wilcoxon(bic, mix).pvalue))
print("  温度 − 最终  = %.6f ± %.6f, Wilcoxon p = %.4f" % (
    (tmp-mix).mean(), (tmp-mix).std(), wilcoxon(tmp, mix).pvalue))
json.dump(rows, open(f"results/finalboot_{a.expid}.json","w"), indent=2)
