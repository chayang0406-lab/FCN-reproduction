"""P2：冷启动评估。

测试集中某字段的取值若在训练时未出现，会被映射为 OOV（id=0）。
这些样本就是"新广告/新物料"。本脚本量化：
  1) 每个字段的冷启动样本占比
  2) 冷启动子集上的 AUC 与整体 AUC 的差距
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
ap.add_argument("--max-test", type=int, default=400000)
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

def predict(Xa):
    outs = []
    with torch.no_grad():
        for i in range(0, len(Xa), 8192):
            bt = torch.from_numpy(Xa[i:i+8192]).to(model.device)
            outs.append(np.asarray(model.forward(bt)["y_pred"].cpu().numpy()).reshape(-1))
    return np.concatenate(outs)

p = predict(X); auc_all = roc_auc_score(y, p)
print("整体 AUC = %.6f | 样本 %d | 正例 %d" % (auc_all, len(y), int(y.sum())))
print("%-16s %-10s %-10s %-10s %-10s" % ("字段", "冷启动占比", "冷启动AUC", "其余AUC", "差距"))
rows = []
for j, f in enumerate(fm.features.keys()):
    oov = fm.features[f].get('oov_idx', 0)
    cold = X[:, j] == oov
    frac = float(cold.mean())
    if cold.sum() < 50 or (~cold).sum() < 50 or y[cold].sum() < 5:
        continue
    auc_cold = roc_auc_score(y[cold], p[cold])
    auc_warm = roc_auc_score(y[~cold], p[~cold])
    rows.append(dict(field=f, frac=frac, auc_cold=float(auc_cold), auc_warm=float(auc_warm),
                     gap=float(auc_warm - auc_cold)))
    print("%-16s %-10.4f %-10.6f %-10.6f %-10.6f" % (f, frac, auc_cold, auc_warm, auc_warm - auc_cold))
os.makedirs("results", exist_ok=True)
json.dump({"expid": a.expid, "auc_all": float(auc_all), "rows": rows},
          open("results/coldstart_%s.json" % a.expid, "w"), indent=2)
