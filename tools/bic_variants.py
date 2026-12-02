"""分支等渗（BIC）的变体对比。

  BIC    : p = 0.5*g_d(p_d) + 0.5*g_s(p_s)
  BIC-w  : p = w*g_d + (1-w)*g_s, w 在留出集上拟合      (+1 参数)
  BIC-T  : p = sigmoid( logit(BIC) / T ), T 在留出集上拟合 (+1 参数)
  BIC-wT : 两者都用                                      (+2 参数)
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
ap.add_argument("--fit-stage", default="valid")
ap.add_argument("--sizes", default="5000,20000,100000,737743")
ap.add_argument("--repeats", type=int, default=3)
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
    elif stage == "train": gen, _ = H5DataLoader(fm, stage="train", **params).make_iterator()
    else: gen = H5DataLoader(fm, stage="test", **params).make_iterator()
    PD, PS, Y = [], [], []
    with torch.no_grad():
        for b in gen:
            o = model.forward(b)
            PD.append(o["y_d"].detach().cpu().numpy().ravel()); PS.append(o["y_s"].detach().cpu().numpy().ravel())
            Y.append(model.get_labels(b).detach().cpu().numpy().ravel())
    cat = lambda L: np.concatenate(L).astype(np.float64)
    return cat(PD), cat(PS), cat(Y)

def lg(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1-1e-12); return np.log(p/(1-p))
def sg(z): return 1/(1+np.exp(-np.clip(z, -30, 30)))
def ece(prob, y, nb):
    o = np.argsort(prob, kind="stable"); e = 0.0
    for idx in np.array_split(o, nb):
        if len(idx): e += len(idx)/len(prob)*abs(float(y[idx].mean())-float(prob[idx].mean()))
    return float(e)
def nll(q, y):
    q = np.asarray(q, dtype=np.float64)
    return -np.mean(y*np.log(np.clip(q,1e-12,1.0)) + (1-y)*np.log(np.clip(1-q,1e-12,1.0)))

pd_f, ps_f, y_f = collect(a.fit_stage); pd_t, ps_t, y_t = collect("test")
sizes = [int(x) for x in a.sizes.split(",")]
res = {}
for n in sizes:
    acc = {k: [] for k in ("bic", "bic_w", "bic_T", "bic_wT")}
    ws, Ts = [], []
    for r in range(a.repeats):
        rng = np.random.default_rng(2000 + r)
        idx = rng.choice(len(y_f), size=min(n, len(y_f)), replace=False)
        gd = IsotonicRegression(out_of_bounds="clip", y_min=1e-7, y_max=1-1e-7).fit(pd_f[idx], y_f[idx])
        gs = IsotonicRegression(out_of_bounds="clip", y_min=1e-7, y_max=1-1e-7).fit(ps_f[idx], y_f[idx])
        cd_f = np.clip(gd.predict(pd_f[idx]), 1e-7, 1-1e-7); cs_f = np.clip(gs.predict(ps_f[idx]), 1e-7, 1-1e-7)
        cd_t = np.clip(gd.predict(pd_t), 1e-7, 1-1e-7); cs_t = np.clip(gs.predict(ps_t), 1e-7, 1-1e-7)
        w = float(minimize_scalar(lambda v: nll(v*cd_f + (1-v)*cs_f, y_f[idx]), bounds=(0,1), method="bounded").x)
        zf = lg(0.5*cd_f + 0.5*cs_f)
        T = float(np.exp(minimize_scalar(lambda lt: nll(sg(zf/np.exp(lt)), y_f[idx]), bounds=(-1.5,1.5), method="bounded").x))
        ws.append(w); Ts.append(T)
        base_t = 0.5*cd_t + 0.5*cs_t
        acc["bic"].append(ece(base_t, y_t, a.bins))
        acc["bic_w"].append(ece(w*cd_t + (1-w)*cs_t, y_t, a.bins))
        acc["bic_T"].append(ece(sg(lg(base_t)/T), y_t, a.bins))
        acc["bic_wT"].append(ece(sg(lg(w*cd_t + (1-w)*cs_t)/T), y_t, a.bins))
    res[n] = {k: {"ece_mean": float(np.mean(v)), "ece_std": float(np.std(v))} for k, v in acc.items()}
    res[n]["w_mean"] = float(np.mean(ws)); res[n]["T_mean"] = float(np.mean(Ts))

os.makedirs("results", exist_ok=True)
json.dump({"expid": a.expid, "sizes": sizes, "res": {str(k): v for k, v in res.items()}},
          open(f"results/bicv_{a.expid}.json", "w"), indent=2)
print("SUMMARY %s" % a.expid)
print("  %-9s %-18s %-18s %-18s %-18s %-7s %-7s" % ("n","BIC","BIC-w","BIC-T","BIC-wT","w","T"))
for n in sizes:
    r = res[n]
    print("  %-9d %-18s %-18s %-18s %-18s %-7.3f %-7.3f" % (
        n, "%.5f±%.5f" % (r["bic"]["ece_mean"], r["bic"]["ece_std"]),
        "%.5f±%.5f" % (r["bic_w"]["ece_mean"], r["bic_w"]["ece_std"]),
        "%.5f±%.5f" % (r["bic_T"]["ece_mean"], r["bic_T"]["ece_std"]),
        "%.5f±%.5f" % (r["bic_wT"]["ece_mean"], r["bic_wT"]["ece_std"]), r["w_mean"], r["T_mean"]))
