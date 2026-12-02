"""证明"自适应开关失效"是分布错配导致，而非方法本身。

iPinYou 上三组对照：
  (a) 拟合=train,         评估=test        —— 错配（真实部署场景）
  (b) 拟合=test 前一半,   评估=test 后一半  —— 同分布（诊断用，非可部署）
  (c) 拟合=train 前一半,  评估=train 后一半  —— train 内部同分布
比较三种情形下 lambda 与 ECE 的表现，并量化 train/test 的分布差异。
"""
import argparse, json, os, sys
import numpy as np, torch
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
from fuxictr.utils import load_config
from fuxictr.features import FeatureMap
from fuxictr.pytorch.dataloaders import H5DataLoader

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True); ap.add_argument("--expid", required=True)
ap.add_argument("--repo", required=True); ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--folds", type=int, default=5); ap.add_argument("--bins", type=int, default=20)
ap.add_argument("--max-train", type=int, default=600000)
a = ap.parse_args()
sys.path.insert(0, a.repo)
import src as model_zoo
params = load_config(a.config, a.expid); params["gpu"] = a.gpu
d = os.path.join(params["data_root"], params["dataset_id"])
fm = FeatureMap(params["dataset_id"], d); fm.load(os.path.join(d, "feature_map.json"), params)
model = getattr(model_zoo, params["model"])(fm, **params)
model.load_weights(os.path.join(params["model_root"], params["dataset_id"], a.expid + ".model"))
model.eval(); model.testing = True

def collect(stage, limit=0):
    gen, _ = H5DataLoader(fm, stage="train", **params).make_iterator() if stage == "train" \
        else (H5DataLoader(fm, stage="test", **params).make_iterator(), None)
    PD, PS, P, Y, X = [], [], [], [], []
    with torch.no_grad():
        for b in gen:
            o = model.forward(b)
            PD.append(o["y_d"].cpu().numpy().ravel()); PS.append(o["y_s"].cpu().numpy().ravel())
            P.append(o["y_pred"].cpu().numpy().ravel()); Y.append(model.get_labels(b).cpu().numpy().ravel())
            X.append(b[:, :].cpu().numpy().astype("int64"))
            if limit and sum(len(v) for v in Y) >= limit: break
    c = lambda L, t=np.float64: np.concatenate(L).astype(t)
    return c(PD), c(PS), c(P), c(Y), c(X, np.int64)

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
GRID = np.arange(0, 1.0001, 0.05)

def run_case(name, pd_f, ps_f, p_f, y_f, pd_t, ps_t, p_t, y_t):
    perm = np.random.default_rng(5).permutation(len(y_f)); parts = np.array_split(perm, a.folds)
    lams = []
    for k in range(a.folds):
        te = parts[k]; tr = np.concatenate([parts[j] for j in range(a.folds) if j != k])
        cal = fit_cal(pd_f[tr], ps_f[tr], p_f[tr], y_f[tr])
        zt, _, zb = zs(cal, pd_f[te], ps_f[te], p_f[te])
        vals = [nll(sg((1-L)*zt + L*zb), y_f[te]) for L in GRID]
        lams.append(float(GRID[int(np.argmin(vals))]))
    lam = float(np.mean(lams))
    cal = fit_cal(pd_f, ps_f, p_f, y_f)
    zt, zi, zb = zs(cal, pd_t, ps_t, p_t)
    r = {"lam": lam, "n_fit": int(len(y_f)), "n_eval": int(len(y_t)),
         "base_fit": float(y_f.mean()), "base_eval": float(y_t.mean())}
    for k, q in (("raw", p_t), ("temp", sg(zt)), ("bic", sg(zb)), ("final", sg((1-lam)*zt + lam*zb))):
        r[k] = {"ece": ece(q, y_t, a.bins), "auc": float(roc_auc_score(y_t, q))}
    print("\n[%s]  n_fit=%d n_eval=%d  base(fit)=%.5f%% base(eval)=%.5f%%  lambda=%.2f" % (
        name, r["n_fit"], r["n_eval"], r["base_fit"]*100, r["base_eval"]*100, lam))
    print("  %-8s %-12s %-12s" % ("方法", "ECE", "AUC"))
    for k in ("raw","temp","bic","final"):
        print("  %-8s %-12.6f %-12.6f" % (k, r[k]["ece"], r[k]["auc"]))
    return r

pd_tr, ps_tr, p_tr, y_tr, X_tr = collect("train", a.max_train)
pd_te, ps_te, p_te, y_te, X_te = collect("test")
print("数据：train %d（前 %d 条）, test %d" % (len(y_tr), a.max_train, len(y_te)))

out = {}
# (c) train 内部同分布
half = len(y_tr)//2
out["train_internal"] = run_case("c) train前一半 → train后一半（同分布）",
    pd_tr[:half], ps_tr[:half], p_tr[:half], y_tr[:half],
    pd_tr[half:], ps_tr[half:], p_tr[half:], y_tr[half:])
# (b) test 内部同分布
h2 = len(y_te)//2
out["test_internal"] = run_case("b) test前一半 → test后一半（同分布）",
    pd_te[:h2], ps_te[:h2], p_te[:h2], y_te[:h2],
    pd_te[h2:], ps_te[h2:], p_te[h2:], y_te[h2:])
# (a) train → test（错配）
out["train_to_test"] = run_case("a) train → test（错配）",
    pd_tr, ps_tr, p_tr, y_tr, pd_te, ps_te, p_te, y_te)

# 分布差异量化
print("\n=== train vs test 的分布差异 ===")
print("  正例率: train %.5f%%  test %.5f%%" % (y_tr.mean()*100, y_te.mean()*100))
for f in fm.features:
    try: idx = fm.get_column_index(f)
    except Exception: continue
    a_tr, a_te = X_tr[:, idx], X_te[:, idx]
    if len(np.unique(a_tr)) > 200: continue
    p_tr_f = np.bincount(a_tr, minlength=np.max(a_te)+1).astype(float); p_tr_f/=p_tr_f.sum()
    p_te_f = np.bincount(a_te, minlength=np.max(a_te)+1).astype(float); p_te_f/=p_te_f.sum()
    tv = 0.5*np.abs(p_tr_f - p_te_f).sum()
    print("  %-18s 总变差 %.4f" % (f, tv))
json.dump(out, open(f"results/match_{a.expid}.json","w"), indent=2)
