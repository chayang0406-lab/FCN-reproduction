"""λ 混合对 ECE 与 AUC 的联合影响；并比较两个混合端点（融合等渗 / BIC-T）。

关键问题：混合削弱了"改变排序"的成分，AUC 的收益会不会被拖回去？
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
ap.add_argument("--field", default="source_system_tab")
ap.add_argument("--sizes", default="5000,20000,100000,300000")
ap.add_argument("--rhos", default="0,0.25,0.5,0.75,1.0")
ap.add_argument("--folds", type=int, default=5); ap.add_argument("--repeats", type=int, default=2)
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
col = fm.get_column_index(a.field)

def collect(stage):
    if stage == "valid": _, gen = H5DataLoader(fm, stage="train", **params).make_iterator()
    else: gen = H5DataLoader(fm, stage="test", **params).make_iterator()
    PD, PS, P, Y, G = [], [], [], [], []
    with torch.no_grad():
        for b in gen:
            o = model.forward(b)
            PD.append(o["y_d"].cpu().numpy().ravel()); PS.append(o["y_s"].cpu().numpy().ravel())
            P.append(o["y_pred"].cpu().numpy().ravel()); Y.append(model.get_labels(b).cpu().numpy().ravel())
            G.append(b[:, col].cpu().numpy().astype("int64"))
    return (np.concatenate(PD).astype(np.float64), np.concatenate(PS).astype(np.float64),
            np.concatenate(P).astype(np.float64), np.concatenate(Y).astype(np.float64), np.concatenate(G))

pd_f, ps_f, p_f, y_f, g_f = collect("valid"); pd_t, ps_t, p_t, y_t, g_t = collect("test")
vals, counts = np.unique(g_f, return_counts=True); v_main = vals[np.argmax(counts)]
mA = g_f == v_main; mB = ~mA; tB = g_t != v_main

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
    zt = lg(pf_)/T
    zi = lg(cl(gi.predict(pf_)))
    zb = lg(0.5*cl(gd.predict(pd_)) + 0.5*cl(gs.predict(ps_)))/Tb
    return zt, zi, zb

GRID = np.arange(0, 1.0001, 0.05)
def lam_argmin(z0, z1, y_):
    vals = [nll(sg((1-L)*z0 + L*z1), y_) for L in GRID]
    return float(GRID[int(np.argmin(vals))])

sizes = [int(x) for x in a.sizes.split(",")]; rhos = [float(x) for x in a.rhos.split(",")]
out = {}
for n in sizes:
    for rho in rhos:
        rec = {k: [] for k in ("temp","iso","bic","mix_iso","mix_bic","lam_iso","lam_bic")}
        for rep in range(a.repeats):
            rng = np.random.default_rng(9000 + rep)
            nB = int(round(n*rho)); nA = n - nB
            iB = rng.choice(np.where(mB)[0], size=nB, replace=nB > mB.sum())
            iA = rng.choice(np.where(mA)[0], size=nA, replace=nA > mA.sum())
            idx = rng.choice(np.concatenate([iB, iA]), size=n, replace=False)
            perm = rng.permutation(n); parts = np.array_split(perm, a.folds)
            # K 折估计两个 λ
            lams_iso, lams_bic = [], []
            for k in range(a.folds):
                te = idx[parts[k]]; tr = idx[np.concatenate([parts[j] for j in range(a.folds) if j != k])]
                cal = fit_cal(pd_f[tr], ps_f[tr], p_f[tr], y_f[tr])
                zt, zi, zb = zs(cal, pd_f[te], ps_f[te], p_f[te])
                lams_iso.append(lam_argmin(zt, zi, y_f[te])); lams_bic.append(lam_argmin(zt, zb, y_f[te]))
            l_iso, l_bic = float(np.mean(lams_iso)), float(np.mean(lams_bic))
            cal = fit_cal(pd_f[idx], ps_f[idx], p_f[idx], y_f[idx])
            zt, zi, zb = zs(cal, pd_t[tB], ps_t[tB], p_t[tB])
            q = {"temp": sg(zt), "iso": sg(zi), "bic": sg(zb),
                 "mix_iso": sg((1-l_iso)*zt + l_iso*zi), "mix_bic": sg((1-l_bic)*zt + l_bic*zb)}
            for k, v in q.items():
                rec[k].append((ece(v, y_t[tB], a.bins), roc_auc_score(y_t[tB], v)))
            rec["lam_iso"].append(l_iso); rec["lam_bic"].append(l_bic)
        out["%d_%.2f" % (n, rho)] = {
            k: (float(np.mean([x[0] for x in v])), float(np.mean([x[1] for x in v]))) if k not in ("lam_iso","lam_bic")
            else float(np.mean(v)) for k, v in rec.items()}

os.makedirs("results", exist_ok=True)
json.dump({"out": out}, open("results/mix_auc.json","w"), indent=2)
print("%-7s %-5s | %-16s %-16s %-16s %-16s %-16s | %-5s %-5s" % (
    "n","rho","temp","iso","bic","mix_iso","mix_bic","λi","λb"))
for n in sizes:
    for rho in rhos:
        r = out["%d_%.2f" % (n, rho)]
        cells = " ".join("%.4f/%.5f" % r[k] for k in ("temp","iso","bic","mix_iso","mix_bic"))
        print("%-7d %-5.2f | %s | %.2f  %.2f" % (n, rho, cells, r["lam_iso"], r["lam_bic"]))
for k in ("temp","iso","bic","mix_iso","mix_bic"):
    print("平均 %-8s ECE %.5f  AUC %.6f" % (k, np.mean([out[c][k][0] for c in out]), np.mean([out[c][k][1] for c in out])))
