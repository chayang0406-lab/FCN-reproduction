"""BIC-T 的推广：在"温度缩放"与"分段映射"之间插值。
    z_lambda = (1-lambda)*(z/T) + lambda*logit(g(p_fused))
    lambda=0 -> 温度缩放；lambda=1 -> 融合等渗
lambda 用 2 折交叉验证在留出集内部选出（一半拟合校准器、另一半拟合 lambda）。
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
ap.add_argument("--repeats", type=int, default=2)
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

sizes = [int(x) for x in a.sizes.split(",")]; rhos = [float(x) for x in a.rhos.split(",")]
res = {}
for n in sizes:
    for rho in rhos:
        acc = {k: [] for k in ("temp","iso","mix","oracle","lam")}
        for rep in range(a.repeats):
            rng = np.random.default_rng(9000 + rep)
            nB = int(round(n*rho)); nA = n - nB
            iB = rng.choice(np.where(mB)[0], size=nB, replace=nB > mB.sum())
            iA = rng.choice(np.where(mA)[0], size=nA, replace=nA > mA.sum())
            idx = np.concatenate([iB, iA]); perm = rng.permutation(len(idx))
            h1, h2 = idx[perm[:len(idx)//2]], idx[perm[len(idx)//2:]]
            T1, g1 = fit_cal(p_f[h1], y_f[h1]); T2, g2 = fit_cal(p_f[h2], y_f[h2])
            za, zb = z_of(T1, g1, p_f[h2])
            la = float(minimize_scalar(lambda L: nll(sg((1-L)*za + L*zb), y_f[h2]), bounds=(0,1), method="bounded").x)
            zc, zd_ = z_of(T2, g2, p_f[h1])
            lb = float(minimize_scalar(lambda L: nll(sg((1-L)*zc + L*zd_), y_f[h1]), bounds=(0,1), method="bounded").x)
            lam = (la + lb) / 2
            Tf, gf = fit_cal(p_f[idx], y_f[idx])
            zt, zi = z_of(Tf, gf, p_t[tB])
            q_t, q_i = sg(zt), sg(zi); q_m = sg((1-lam)*zt + lam*zi)
            e_t = ece(q_t, y_t[tB], a.bins); e_i = ece(q_i, y_t[tB], a.bins)
            acc["temp"].append(e_t); acc["iso"].append(e_i)
            acc["mix"].append(ece(q_m, y_t[tB], a.bins)); acc["oracle"].append(min(e_t, e_i)); acc["lam"].append(lam)
        res["%d_%.2f" % (n, rho)] = {k: float(np.mean(v)) for k, v in acc.items()}

os.makedirs("results", exist_ok=True)
json.dump({"sizes": sizes, "rhos": rhos, "res": res}, open("results/lambda_mix_kkbox.json","w"), indent=2)
print("%-8s %-5s %-9s %-9s %-9s %-9s %-6s" % ("n","rho","温度","等渗","混合","oracle","λ"))
gaps = []
for n in sizes:
    for rho in rhos:
        r = res["%d_%.2f" % (n, rho)]; gaps.append(r["mix"] - r["oracle"])
        print("%-8d %-5.2f %-9.5f %-9.5f %-9.5f %-9.5f %-6.2f" % (
            n, rho, r["temp"], r["iso"], r["mix"], r["oracle"], r["lam"]))
print("混合 vs oracle 平均差距 %.6f（最大绝对 %.6f）" % (float(np.mean(gaps)), float(np.max(np.abs(gaps)))))
