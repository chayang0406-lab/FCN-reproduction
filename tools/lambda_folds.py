"""检验:lambda 的估计偏差是否来自交叉验证折数。

K 折时每折的校准器只用 (K-1)/K 的数据；K 越大越接近部署时的全量校准器，
lambda 的估计应越接近最优。只测几个代表性格子以节省时间。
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
ap.add_argument("--cells", default="100000:1.0,100000:0.5,300000:1.0,300000:0.5")
ap.add_argument("--folds", default="2,5,10")
ap.add_argument("--repeats", type=int, default=2); ap.add_argument("--bins", type=int, default=20)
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

cells = [(int(c.split(":")[0]), float(c.split(":")[1])) for c in a.cells.split(",")]
folds = [int(x) for x in a.folds.split(",")]
out = {}
for n, rho in cells:
    for K in folds:
        rec = {"mix": [], "oracle": [], "lam": [], "temp": [], "iso": []}
        for rep in range(a.repeats):
            rng = np.random.default_rng(9000 + rep)
            nB = int(round(n*rho)); nA = n - nB
            iB = rng.choice(np.where(mB)[0], size=nB, replace=nB > mB.sum())
            iA = rng.choice(np.where(mA)[0], size=nA, replace=nA > mA.sum())
            idx = rng.choice(np.concatenate([iB, iA]), size=n, replace=False)
            perm = rng.permutation(n); parts = np.array_split(perm, K)
            lams = []
            for k in range(K):
                te = idx[parts[k]]; tr = idx[np.concatenate([parts[j] for j in range(K) if j != k])]
                Tk, gk = fit_cal(p_f[tr], y_f[tr])
                zt, zi = z_of(Tk, gk, p_f[te])
                lams.append(float(minimize_scalar(lambda L: nll(sg((1-L)*zt + L*zi), y_f[te]),
                                                  bounds=(0,1), method="bounded").x))
            lam = float(np.mean(lams))
            Tf, gf = fit_cal(p_f[idx], y_f[idx])
            zt, zi = z_of(Tf, gf, p_t[tB])
            q_t, q_i = sg(zt), sg(zi); q_m = sg((1-lam)*zt + lam*zi)
            e_t = ece(q_t, y_t[tB], a.bins); e_i = ece(q_i, y_t[tB], a.bins)
            rec["temp"].append(e_t); rec["iso"].append(e_i)
            rec["mix"].append(ece(q_m, y_t[tB], a.bins)); rec["oracle"].append(min(e_t,e_i)); rec["lam"].append(lam)
        out["%d_%.2f_K%d" % (n, rho, K)] = {k: float(np.mean(v)) for k, v in rec.items()}

os.makedirs("results", exist_ok=True)
json.dump({"out": out}, open("results/lambda_folds.json","w"), indent=2)
print("%-8s %-5s %-4s %-9s %-9s %-9s %-7s %-9s" % ("n","rho","K","温度","等渗","混合","λ","gap"))
for n, rho in cells:
    for K in folds:
        r = out["%d_%.2f_K%d" % (n, rho, K)]
        print("%-8d %-5.2f %-4d %-9.5f %-9.5f %-9.5f %-7.2f %-9.5f" % (
            n, rho, K, r["temp"], r["iso"], r["mix"], r["lam"], r["mix"]-r["oracle"]))
