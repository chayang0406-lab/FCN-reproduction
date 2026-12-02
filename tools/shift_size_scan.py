"""二维扫描：留出集规模 × 分布匹配比例。

rho = 拟合集中来自目标分布(B)的样本占比。
rho=1 完全匹配，rho=0 完全错配。
对每个 (n, rho) 拟合并评估三种校准器，找出"匹配比例不足时需要多少样本"。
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

pd_f, ps_f, p_f, y_f, g_f = collect("valid")
pd_t, ps_t, p_t, y_t, g_t = collect("test")
vals, counts = np.unique(g_f, return_counts=True)
v_main = vals[np.argmax(counts)]
mA = g_f == v_main; mB = ~mA
tB = g_t != v_main            # 目标分布 = B 组
print("A n=%d, B n=%d | test-B n=%d" % (mA.sum(), mB.sum(), tB.sum()))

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

sizes = [int(x) for x in a.sizes.split(",")]; rhos = [float(x) for x in a.rhos.split(",")]
out = {}
for n in sizes:
    for rho in rhos:
        rec = {"temp": [], "iso": [], "bic": []}
        for rep in range(a.repeats):
            rng = np.random.default_rng(9000 + rep)
            nB = int(round(n * rho)); nA = n - nB
            iB = rng.choice(np.where(mB)[0], size=nB, replace=nB > mB.sum())
            iA = rng.choice(np.where(mA)[0], size=nA, replace=nA > mA.sum())
            idx = np.concatenate([iB, iA])
            d_, s_, p_, y_ = pd_f[idx], ps_f[idx], p_f[idx], y_f[idx]
            T = float(np.exp(minimize_scalar(lambda lt: nll(sg(lg(p_)/np.exp(lt)), y_),
                                             bounds=(-1.5,1.5), method="bounded").x))
            iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-7, y_max=1-1e-7).fit(p_, y_)
            gd = IsotonicRegression(out_of_bounds="clip", y_min=1e-7, y_max=1-1e-7).fit(d_, y_)
            gs = IsotonicRegression(out_of_bounds="clip", y_min=1e-7, y_max=1-1e-7).fit(s_, y_)
            cf = 0.5*np.clip(gd.predict(d_),1e-7,1-1e-7) + 0.5*np.clip(gs.predict(s_),1e-7,1-1e-7)
            Tb = float(np.exp(minimize_scalar(lambda lt: nll(sg(lg(cf)/np.exp(lt)), y_),
                                              bounds=(-1.5,1.5), method="bounded").x))
            dt_, st_, pt_ = pd_t[tB], ps_t[tB], p_t[tB]
            q_t = sg(lg(pt_)/T)
            q_i = np.clip(iso.predict(pt_), 1e-7, 1-1e-7)
            q_b = sg(lg(0.5*np.clip(gd.predict(dt_),1e-7,1-1e-7) + 0.5*np.clip(gs.predict(st_),1e-7,1-1e-7))/Tb)
            rec["temp"].append(ece(q_t, y_t[tB], a.bins)); rec["iso"].append(ece(q_i, y_t[tB], a.bins))
            rec["bic"].append(ece(q_b, y_t[tB], a.bins))
        out["%d_%.2f" % (n, rho)] = {k: float(np.mean(v)) for k, v in rec.items()}

os.makedirs("results", exist_ok=True)
json.dump({"sizes": sizes, "rhos": rhos, "out": out}, open("results/shift2d_kkbox.json","w"), indent=2)
print("%-8s %-6s %-10s %-10s %-10s %-10s" % ("n","rho","温度缩放","融合等渗","BIC-T","等渗/温度"))
for n in sizes:
    for rho in rhos:
        r = out["%d_%.2f" % (n, rho)]
        print("%-8d %-6.2f %-10.5f %-10.5f %-10.5f %-10.2f" % (n, rho, r["temp"], r["iso"], r["bic"], r["iso"]/r["temp"]))
