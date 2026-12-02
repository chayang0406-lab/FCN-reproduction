"""导出可靠性图所需的分箱统计（供本地绘图）。"""
import argparse, json, os, sys
import numpy as np, torch
from fuxictr.utils import load_config
from fuxictr.features import FeatureMap
from fuxictr.pytorch.dataloaders import H5DataLoader
from sklearn.isotonic import IsotonicRegression

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True); ap.add_argument("--expid", required=True)
ap.add_argument("--repo", required=True); ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--fit-stage", default="valid"); ap.add_argument("--max-batches", type=int, default=0)
ap.add_argument("--bins", type=int, default=15)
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
    P, Y = [], []
    with torch.no_grad():
        for i, b in enumerate(gen):
            if mb and i >= mb: break
            o = model.forward(b)
            P.append(o["y_pred"].detach().cpu().numpy().ravel()); Y.append(model.get_labels(b).detach().cpu().numpy().ravel())
    return np.concatenate(P).astype(np.float64), np.concatenate(Y).astype(np.float64)

pt, yt = collect("test"); pf, yf = collect(a.fit_stage, a.max_batches)
iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-7, y_max=1-1e-7).fit(pf, yf)
pt_iso = np.clip(iso.predict(pt), 1e-7, 1-1e-7)
def lg(p):
    p = np.asarray(p, dtype=np.float64); p = np.clip(p, 1e-12, 1-1e-12); return np.log(p/(1-p))
zl = lg(pt)
best_T, best = 1.0, 1e18
for T in np.arange(0.5, 3.01, 0.02):
    q = 1/(1+np.exp(-np.clip(zl/T, -30, 30))); q = np.clip(q, 1e-12, 1)
    nll = -np.mean(yt*np.log(q) + (1-yt)*np.log(np.clip(1-q, 1e-12, 1)))
    if nll < best: best, best_T = nll, float(T)
pt_ts = 1/(1+np.exp(-np.clip(zl/best_T, -30, 30)))

def bins(prob, label, nb):
    o = np.argsort(prob, kind="stable"); out = []
    for idx in np.array_split(o, nb):
        if len(idx) == 0: continue
        out.append({"conf": float(prob[idx].mean()), "acc": float(label[idx].mean()), "frac": len(idx)/len(prob)})
    return out
res = {"expid": a.expid, "T": best_T, "n": int(len(yt)), "base": float(yt.mean()),
       "raw": bins(pt, yt, a.bins), "ts": bins(pt_ts, yt, a.bins), "iso": bins(pt_iso, yt, a.bins)}
os.makedirs("results", exist_ok=True)
json.dump(res, open(f"results/reliability_{a.expid}.json", "w"), indent=2)
print("EXPORTED", a.expid, "bins=", len(res["raw"]), "T=", best_T)
