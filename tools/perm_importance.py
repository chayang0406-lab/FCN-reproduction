"""置换重要性：逐个字段打乱，看 AUC/ECE 变化，量化特征贡献与冗余。

问题来源：文献指出"并非所有特征交互都有贡献，无法解释的预测不可靠"。
本脚本给出零成本的字段级贡献排序。
"""
import argparse, json, os, sys
import numpy as np, torch
from sklearn.metrics import roc_auc_score
from fuxictr.utils import load_config
from fuxictr.features import FeatureMap
from fuxictr.pytorch.dataloaders import H5DataLoader

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True); ap.add_argument("--expid", required=True)
ap.add_argument("--repo", required=True); ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--repeats", type=int, default=3); ap.add_argument("--bins", type=int, default=10)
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
with torch.no_grad():
    for b in gen:
        o = model.forward(b)
        Y.append(model.get_labels(b).cpu().numpy().ravel())
        X.append(b.cpu().numpy().astype("int64"))
Xa = np.concatenate(X); y = np.concatenate(Y).astype(np.float64)

def predict(Xarr):
    outs = []
    with torch.no_grad():
        for i in range(0, len(Xarr), 8192):
            bt = torch.from_numpy(Xarr[i:i+8192]).to(model.device if hasattr(model,"device") else "cuda")
            outs.append(model.forward({"id": bt})["y_pred"].cpu().numpy().ravel()
                        if False else model.forward(bt)["y_pred"].cpu().numpy().ravel())
    return np.concatenate(outs)

def ece(prob, y_, nb):
    o = np.argsort(prob, kind="stable"); e = 0.0
    for idx in np.array_split(o, nb):
        if len(idx): e += len(idx)/len(prob)*abs(float(y_[idx].mean())-float(prob[idx].mean()))
    return float(e)

p0 = predict(Xa)
auc0 = roc_auc_score(y, p0); ece0 = ece(p0, y, a.bins)
print("基线: AUC %.6f | ECE %.6f" % (auc0, ece0))
print("%-14s %-11s %-11s %-11s" % ("字段", "AUC", "ΔAUC", "ΔECE"))
rows = []
rng = np.random.default_rng(7)
for f in fm.features:
    try: idx = fm.get_column_index(f)
    except Exception: continue
    drops = []
    for r in range(a.repeats):
        Xp = Xa.copy(); Xp[:, idx] = rng.permutation(Xp[:, idx])
        pq = predict(Xp)
        drops.append((roc_auc_score(y, pq), ece(pq, y, a.bins)))
    auc_m = float(np.mean([d_[0] for d_ in drops])); ece_m = float(np.mean([d_[1] for d_ in drops]))
    rows.append({"field": f, "auc": auc_m, "d_auc": auc0-auc_m, "d_ece": ece_m-ece0})
rows.sort(key=lambda r: -r["d_auc"])
for r in rows:
    print("%-14s %-11.6f %-11.6f %-11.6f" % (r["field"], r["auc"], r["d_auc"], r["d_ece"]))
os.makedirs("results", exist_ok=True)
json.dump({"expid": a.expid, "base": {"auc": auc0, "ece": ece0}, "rows": rows},
          open(f"results/permimp_{a.expid}.json","w"), indent=2)
