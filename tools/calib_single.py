"""单输出模型的校准分析（raw / temp / iso / mix），适用于任意模型族。"""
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
ap.add_argument("--bins", type=int, default=10); ap.add_argument("--grid", type=float, default=0.05)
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
    P, Y = [], []
    with torch.no_grad():
        for b in gen:
            o = model.forward(b)
            P.append(np.asarray(o["y_pred"].cpu().numpy()).reshape(-1))
            Y.append(np.asarray(model.get_labels(b).cpu().numpy()).reshape(-1))
    return np.concatenate(P).astype(np.float64), np.concatenate(Y).astype(np.float64)

lg = lambda p: np.log(np.clip(p,1e-12,1-1e-12)/(1-np.clip(p,1e-12,1-1e-12)))
sg = lambda z: 1/(1+np.exp(-np.clip(z,-30,30)))
def nll(q, y):
    q = np.clip(q,1e-12,1-1e-12)
    return -np.mean(y*np.log(q) + (1-y)*np.log(1-q))
def ece(prob, y, nb):
    o = np.argsort(prob, kind="stable"); e = 0.0
    for idx in np.array_split(o, nb):
        if len(idx): e += len(idx)/len(prob)*abs(float(y[idx].mean())-float(prob[idx].mean()))
    return float(e)
cl = lambda v: np.clip(v, 1e-7, 1-1e-7)
iso = lambda p_, y_: IsotonicRegression(out_of_bounds="clip", y_min=1e-7, y_max=1-1e-7).fit(p_, y_)

p_v, y_v = collect("valid"); p_t, y_t = collect("test")
T = float(np.exp(minimize_scalar(lambda lt: nll(sg(lg(p_v)/np.exp(lt)), y_v),
                                 bounds=(-2,2), method="bounded").x))
g = iso(p_v, y_v)
z_v_t, z_t_t = lg(p_v)/T, lg(p_t)/T
z_v_i, z_t_i = lg(cl(g.predict(p_v))), lg(cl(g.predict(p_t)))
best = None
for lam in np.arange(0, 1.0001, a.grid):
    v = nll(sg((1-lam)*z_v_t + lam*z_v_i), y_v)
    if best is None or v < best[1]: best = (float(lam), float(v))
lam = best[0]
cands = {
 "raw": (p_t, None),
 "temp": (sg(z_t_t), T),
 "iso": (cl(g.predict(p_t)), None),
 "mix": (sg((1-lam)*z_t_t + lam*z_t_i), lam),
}
print("MODEL %s | lambda=%.2f | T=%.4f | n=%d | base=%.4f" % (a.expid, lam, T, len(y_t), y_t.mean()))
print("%-8s %-11s %-11s %-11s" % ("方法","ECE","AUC","Brier"))
out = {}
for k, (q, extra) in cands.items():
    out[k] = {"ece": ece(q, y_t, a.bins), "auc": float(roc_auc_score(y_t, q)),
              "brier": float(np.mean((q-y_t)**2))}
    print("%-8s %-11.6f %-11.6f %-11.6f" % (k, out[k]["ece"], out[k]["auc"], out[k]["brier"]))
os.makedirs("results", exist_ok=True)
json.dump({"expid": a.expid, "lambda": lam, "T": T, "res": out},
          open(f"results/calib_single_{a.expid}.json","w"), indent=2)
