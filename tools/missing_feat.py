"""E2：上游特征缺失鲁棒性。

真实系统中特征由上游服务提供，任一字段可能因故障、超时或版本不一致而缺失。
本脚本在推理时把单个字段整体置为 OOV（模拟该字段不可用），
测量 AUC 与 LogLoss 的退化，用于回答"哪个字段最不能缺、降级时该保谁"。

同时给出"缺失该字段后重新训练"的结果对比（若指定 --retrain-log），
以区分"临时缺失"与"长期缺失"。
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
ap.add_argument("--max-test", type=int, default=300000)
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
print("评估样本 %d | 字段数 %d" % (len(y), X.shape[1]))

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
print("完整特征：AUC %.6f | LogLoss %.8f" % (auc0, ll0))
print("%-16s %-11s %-11s %-12s" % ("缺失字段", "AUC", "ΔAUC", "ΔLogLoss"))
rows = []
for j, f in enumerate(fm.features.keys()):
    Xm = X.copy(); Xm[:, j] = 0        # 置为 OOV/PAD
    pm = predict(Xm)
    auc = roc_auc_score(y, pm)
    rows.append((f, float(auc), float(auc0 - auc), float(ll(pm, y) - ll0)))
rows.sort(key=lambda r: -r[2])
for f, auc, da, dl in rows:
    print("%-16s %-11.6f %-11.6f %+.8f" % (f, auc, da, dl))
os.makedirs("results", exist_ok=True)
json.dump({"expid": a.expid, "auc_full": float(auc0),
           "rows": [{"field": r[0], "auc": r[1], "d_auc": r[2], "d_ll": r[3]} for r in rows]},
          open("results/missfeat_%s.json" % a.expid, "w"), indent=2)
