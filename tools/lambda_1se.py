"""lambda 的 1-SE 规则：取"与最优无显著差异"中最小的 lambda。

动机：13.5 发现小样本下 lambda 估计不稳，最差格子（n=5k, rho=0）
混合比纯温度缩放差 31.6%。1-SE 规则是模型选择的保守化标准手段，
应把不确定的场合自动推向 lambda=0。

    lambda*    = argmin mean_NLL
    lambda_1se = min{ lambda : mean_NLL(lambda) <= mean_NLL(lambda*) + SE(lambda*) }

SE 为 K 折间 NLL 的标准误。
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
def fit_cal(p_, y_):
    T = float(np.exp(minimize_scalar(lambda lt: nll(sg(lg(p_)/np.exp(lt)), y_),
                                     bounds=(-1.5,1.5), method="bounded").x))
    return T, IsotonicRegression(out_of_bounds="clip", y_min=1e-7, y_max=1-1e-7).fit(p_, y_)
def z_of(T, g, p_):
    return (lg(p_)/T, lg(np.clip(g.predict(p_), 1e-7, 1-1e-7)))

GRID = np.arange(0, 1.0001, 0.05)
sizes = [int(x) for x in a.sizes.split(",")]; rhos = [float(x) for x in a.rhos.split(",")]
out = {}
for n in sizes:
    for rho in rhos:
        rec = {k: [] for k in ("temp","iso","mix_star","mix_1se","oracle","lam_star","lam_1se")}
        for rep in range(a.repeats):
            rng = np.random.default_rng(9000 + rep)
            nB = int(round(n*rho)); nA = n - nB
            iB = rng.choice(np.where(mB)[0], size=nB, replace=nB > mB.sum())
            iA = rng.choice(np.where(mA)[0], size=nA, replace=nA > mA.sum())
            idx = rng.choice(np.concatenate([iB, iA]), size=n, replace=False)
            perm = rng.permutation(n); parts = np.array_split(perm, a.folds)
            nll_mat = []
            for k in range(a.folds):
                te = idx[parts[k]]; tr = idx[np.concatenate([parts[j] for j in range(a.folds) if j != k])]
                Tk, gk = fit_cal(p_f[tr], y_f[tr])
                zt, zi = z_of(Tk, gk, p_f[te])
                nll_mat.append([nll(sg((1-L)*zt + L*zi), y_f[te]) for L in GRID])
            nll_mat = np.array(nll_mat)
            mean_nll = nll_mat.mean(0); se_nll = nll_mat.std(0, ddof=1) / np.sqrt(a.folds)
            i_best = int(np.argmin(mean_nll))
            thr = mean_nll[i_best] + se_nll[i_best]
            i_1se = int(np.where(mean_nll <= thr)[0][0])
            lam_star = float(GRID[i_best]); lam_1se = float(GRID[i_1se])
            Tf, gf = fit_cal(p_f[idx], y_f[idx])
            zt, zi = z_of(Tf, gf, p_t[tB])
            q_t, q_i = sg(zt), sg(zi)
            e_t = ece(q_t, y_t[tB], a.bins); e_i = ece(q_i, y_t[tB], a.bins)
            rec["temp"].append(e_t); rec["iso"].append(e_i)
            rec["mix_star"].append(ece(sg((1-lam_star)*zt + lam_star*zi), y_t[tB], a.bins))
            rec["mix_1se"].append(ece(sg((1-lam_1se)*zt + lam_1se*zi), y_t[tB], a.bins))
            rec["oracle"].append(min(e_t, e_i))
            rec["lam_star"].append(lam_star); rec["lam_1se"].append(lam_1se)
        out["%d_%.2f" % (n, rho)] = {k: float(np.mean(v)) for k, v in rec.items()}

os.makedirs("results", exist_ok=True)
json.dump({"out": out}, open("results/lambda_1se.json","w"), indent=2)
print("%-8s %-5s %-9s %-9s %-9s %-9s %-8s %-7s" % ("n","rho","温度","等渗","argmin","1-SE","λ*","λ_1se"))
g_star, g_1se = [], []
for n in sizes:
    for rho in rhos:
        r = out["%d_%.2f" % (n, rho)]
        g_star.append(r["mix_star"]-r["oracle"]); g_1se.append(r["mix_1se"]-r["oracle"])
        print("%-8d %-5.2f %-9.5f %-9.5f %-9.5f %-9.5f %-8.2f %-7.2f" % (
            n, rho, r["temp"], r["iso"], r["mix_star"], r["mix_1se"], r["lam_star"], r["lam_1se"]))
ms = float(np.mean([out[k]["mix_star"] for k in out])); m1 = float(np.mean([out[k]["mix_1se"] for k in out]))
mt = float(np.mean([out[k]["temp"] for k in out])); mi = float(np.mean([out[k]["iso"] for k in out]))
print("平均 ECE：温度 %.5f | 等渗 %.5f | argmin %.5f | 1-SE %.5f" % (mt, mi, ms, m1))
print("与 oracle 平均差：argmin %.6f | 1-SE %.6f" % (float(np.mean(g_star)), float(np.mean(g_1se))))
print("最差格：argmin %.5f | 1-SE %.5f | 温度 %.5f" % (
    max(out[k]["mix_star"] for k in out), max(out[k]["mix_1se"] for k in out), max(out[k]["temp"] for k in out)))
