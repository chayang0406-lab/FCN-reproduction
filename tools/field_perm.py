"""字段级置换重要性（推理期，零训练）：打乱单个字段的取值，测 AUC/LogLoss 变化。"""
import argparse, json, os, sys
import numpy as np, torch
from sklearn.metrics import roc_auc_score
from fuxictr.utils import load_config
from fuxictr.features import FeatureMap
from fuxictr.pytorch.dataloaders import H5DataLoader

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True); ap.add_argument("--expid", required=True)
ap.add_argument("--repo", required=True); ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--max-test", type=int, default=200000); ap.add_argument("--repeats", type=int, default=3)
a = ap.parse_args()
sys.path.insert(0, a.repo)
import src as model_zoo
params = load_config(a.config, a.expid); params["gpu"] = a.gpu
d = os.path.join(params["data_root"], params["dataset_id"])
fm = FeatureMap(params["dataset_id"], d); fm.load(os.path.join(d, "feature_map.json"), params)
model = getattr(model_zoo, params["model"])(fm, **params)
model.load_weights(os.path.join(params["model_root"], params["dataset_id"], a.expid + ".model"))
model.eval(); model.testing = True
gen = H5DataLoader(fm, stage="test", **params).make_iterator()
X, Y = [], []
for b in gen:
    Y.append(np.asarray(model.get_labels(b).cpu().numpy()).reshape(-1))
    X.append(np.asarray(b.cpu().numpy()).reshape(len(Y[-1]), -1).astype(np.int64))
X = np.concatenate(X); y = np.concatenate(Y).astype(np.float64)
if a.max_test and len(y) > a.max_test:
    idx = np.random.default_rng(0).choice(len(y), a.max_test, replace=False)
    X, y = X[idx], y[idx]
print("评估样本:", len(y), "| 字段数:", X.shape[1])

def predict(Xa):
    outs = []
    with torch.no_grad():
        for i in range(0, len(Xa), 8192):
            bt = torch.from_numpy(Xa[i:i+8192]).to(model.device)
            outs.append(np.asarray(model.forward(bt)["y_pred"].cpu().numpy()).reshape(-1))
    return np.concatenate(outs)

def ll(p, yy):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(yy * np.log(p) + (1 - yy) * np.log(1 - p)))

p0 = predict(X); auc0, ll0 = roc_auc_score(y, p0), ll(p0, y)
print("基线: AUC %.6f | LogLoss %.8f" % (auc0, ll0))
print("%-14s %-10s %-12s %-12s" % ("字段", "取值数", "ΔAUC", "ΔLogLoss"))
rows = []
rng = np.random.default_rng(7)
for j, f in enumerate(fm.features.keys()):
    d1, d2 = [], []
    for _ in range(a.repeats):
        Xp = X.copy(); Xp[:, j] = rng.permutation(Xp[:, j])
        pq = predict(Xp); d1.append(auc0 - roc_auc_score(y, pq)); d2.append(ll(pq, y) - ll0)
    rows.append((f, int(len(np.unique(X[:, j]))), float(np.mean(d1)), float(np.mean(d2))))
rows.sort(key=lambda r: -r[2])
for f, nv, da, dl in rows:
    print("%-14s %-10d %+.6f     %+.8f" % (f, nv, da, dl))
json.dump(rows, open("results/field_perm_%s.json" % a.expid, "w"), indent=2)
