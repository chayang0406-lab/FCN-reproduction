"""评估哈希分桶后的冷启动子集表现。

"冷启动样本" = 该字段取值为 RARE_* 桶的测试样本（即训练中出现少于 min_count 次或完全未出现的值）。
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
ap.add_argument("--field", default="slotid")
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

vocab = json.load(open(os.path.join(d, "feature_vocab.json")))[a.field]
rare_ids = {v for k, v in vocab.items() if str(k).startswith("RARE_")}
print("字段 %s | 桶数 %d | 词表 %d" % (a.field, len(rare_ids), len(vocab)))

def predict(Xa):
    outs = []
    with torch.no_grad():
        for i in range(0, len(Xa), 8192):
            bt = torch.from_numpy(Xa[i:i+8192]).to(model.device)
            outs.append(np.asarray(model.forward(bt)["y_pred"].cpu().numpy()).reshape(-1))
    return np.concatenate(outs)

p = predict(X)
j = list(fm.features.keys()).index(a.field)
cold = np.isin(X[:, j], list(rare_ids))
print("整体 AUC = %.6f" % roc_auc_score(y, p))
print("冷启动样本 %d 条 (%.2f%%) | 正例 %d" % (cold.sum(), cold.mean() * 100, int(y[cold].sum())))
if y[cold].sum() >= 10:
    print("冷启动 AUC = %.6f | 其余 AUC = %.6f" % (
        roc_auc_score(y[cold], p[cold]), roc_auc_score(y[~cold], p[~cold])))
