"""融合权重 alpha 对 AUC 与 ECE 的联合影响（零成本，用已训模型）。

回答：固定 0.5 的融合，是否在"校准"维度上也是最优？
"""
import argparse, json, os, sys
import numpy as np, torch
from fuxictr.utils import load_config
from fuxictr.features import FeatureMap
from fuxictr.pytorch.dataloaders import H5DataLoader
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True); ap.add_argument("--expid", required=True)
ap.add_argument("--repo", required=True); ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--bins", type=int, default=20); ap.add_argument("--step", type=float, default=0.05)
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
PD, PS, Y = [], [], []
with torch.no_grad():
    for batch in gen:
        o = model.forward(batch)
        PD.append(o["y_d"].detach().cpu().numpy().ravel())
        PS.append(o["y_s"].detach().cpu().numpy().ravel())
        Y.append(model.get_labels(batch).detach().cpu().numpy().ravel())
pd_, ps_, y = map(np.concatenate, (PD, PS, Y))

def lg(p):
    p = np.clip(p, 1e-9, 1 - 1e-9); return np.log(p / (1 - p))
def ece(prob, label, bins):
    order = np.argsort(prob, kind="stable"); chunks = np.array_split(order, bins)
    return float(sum(len(i)/len(prob) * abs(float(label[i].mean()) - float(prob[i].mean())) for i in chunks if len(i)))

print("NaN check: pd=%d ps=%d y=%d" % (np.isnan(pd_).sum(), np.isnan(ps_).sum(), np.isnan(y).sum()))
zd = np.nan_to_num(lg(pd_), nan=0.0, posinf=30.0, neginf=-30.0)
zs = np.nan_to_num(lg(ps_), nan=0.0, posinf=30.0, neginf=-30.0)
rows = []
for al in np.arange(0, 1.0001, a.step):
    prob = 1 / (1 + np.exp(-np.clip(al*zd + (1-al)*zs, -30, 30)))
    rows.append({"alpha": round(float(al), 3), "auc": float(roc_auc_score(y, prob)), "ece": ece(prob, y, a.bins)})

best_auc = max(rows, key=lambda r: r["auc"]); best_ece = min(rows, key=lambda r: r["ece"])
at05 = [r for r in rows if abs(r["alpha"] - 0.5) < 1e-9][0]
os.makedirs("results", exist_ok=True)
json.dump({"expid": a.expid, "rows": rows}, open(f"results/fusioncalib_{a.expid}.json", "w"), indent=2)
print("SUMMARY %s | @0.5: AUC %.6f ECE %.6f | best-AUC alpha=%.2f (AUC %.6f, ECE %.6f) | best-ECE alpha=%.2f (ECE %.6f, AUC %.6f)" % (
    a.expid, at05["auc"], at05["ece"], best_auc["alpha"], best_auc["auc"], best_auc["ece"],
    best_ece["alpha"], best_ece["ece"], best_ece["auc"]))
