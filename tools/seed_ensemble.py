"""P6b：种子集成——平均多个种子的预测能否降低抖动并提升精度。"""
import argparse, itertools, json, os, sys
import numpy as np, torch
from sklearn.metrics import roc_auc_score
from fuxictr.utils import load_config
from fuxictr.features import FeatureMap
from fuxictr.pytorch.dataloaders import H5DataLoader

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True); ap.add_argument("--repo", required=True)
ap.add_argument("--expids", required=True); ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--max-test", type=int, default=800000)
a = ap.parse_args()
sys.path.insert(0, a.repo)
import src as model_zoo

def get_preds(expid):
    params = load_config(a.config, expid); params["gpu"] = a.gpu
    d = os.path.join(params["data_root"], params["dataset_id"])
    fm = FeatureMap(params["dataset_id"], d); fm.load(os.path.join(d, "feature_map.json"), params)
    m = getattr(model_zoo, params["model"])(fm, **params)
    m.load_weights(os.path.join(params["model_root"], params["dataset_id"], expid + ".model"))
    m.eval(); m.testing = True
    gen = H5DataLoader(fm, stage="test", **params).make_iterator()
    P, Y = [], []
    for b in gen:
        Y.append(np.asarray(m.get_labels(b).cpu().numpy()).reshape(-1))
        with torch.no_grad():
            P.append(np.asarray(m.forward(b)["y_pred"].cpu().numpy()).reshape(-1))
    return np.concatenate(P).astype(np.float64), np.concatenate(Y).astype(np.float64)

expids = a.expids.split(",")
P, y = [], None
for e in expids:
    p, yy = get_preds(e)
    if a.max_test and len(yy) > a.max_test:
        idx = np.random.default_rng(0).choice(len(yy), a.max_test, replace=False)
        p, yy = p[idx], yy[idx]
    P.append(p); y = yy
P = np.array(P)
print("测试样本 %d | 模型 %d" % (len(y), len(P)))
print("%-24s %-10s" % ("配置", "AUC"))
singles = []
for i, e in enumerate(expids):
    a_i = roc_auc_score(y, P[i]); singles.append(a_i)
    print("%-24s %-10.6f" % (e, a_i))
print("单模型均值               %.6f ± %.6f" % (np.mean(singles), np.std(singles, ddof=1)))
print("单模型最优               %.6f" % max(singles))
ens = P.mean(axis=0)
print("%-24s %-10.6f" % ("5 种子集成", roc_auc_score(y, ens)))
# 子集集成
for k in (2, 3):
    vals = []
    for combo in itertools.combinations(range(len(P)), k):
        vals.append(roc_auc_score(y, P[list(combo)].mean(axis=0)))
    print("%d 种子集成（%d 组）均值    %.6f（范围 %.6f ~ %.6f）" % (
        k, len(vals), np.mean(vals), min(vals), max(vals)))
