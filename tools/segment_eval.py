"""P5：分群评估——定位模型表现显著偏弱的流量段。

整体 AUC 会掩盖局部失效。本脚本按关键维度分组计算 AUC 与 LogLoss，
找出显著低于整体的分组，用于决定是否需要分群建模或降级。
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
ap.add_argument("--fields", default="adexchange,slotprice,slotformat,slotvisibility")
ap.add_argument("--min-n", type=int, default=30000)
ap.add_argument("--min-pos", type=int, default=100)
a = ap.parse_args()
sys.path.insert(0, a.repo)
import src as model_zoo
params = load_config(a.config, a.expid); params["gpu"] = a.gpu
d = os.path.join(params["data_root"], params["dataset_id"])
fm = FeatureMap(params["dataset_id"], d); fm.load(os.path.join(d, "feature_map.json"), params)
m = getattr(model_zoo, params["model"])(fm, **params)
m.load_weights(os.path.join(params["model_root"], params["dataset_id"], a.expid + ".model"))
m.eval(); m.testing = True
gen = H5DataLoader(fm, stage="test", **params).make_iterator()
X, Y = [], []
for b in gen:
    Y.append(np.asarray(m.get_labels(b).cpu().numpy()).reshape(-1))
    X.append(np.asarray(b.cpu().numpy()).reshape(len(Y[-1]), -1).astype(np.int64))
X = np.concatenate(X); y = np.concatenate(Y).astype(np.float64)
P = []
with torch.no_grad():
    for i in range(0, len(X), 8192):
        bt = torch.from_numpy(X[i:i+8192]).to(m.device)
        P.append(np.asarray(m.forward(bt)["y_pred"].cpu().numpy()).reshape(-1))
p = np.concatenate(P)

auc_all = roc_auc_score(y, p)
ctr_all = y.mean()
print("整体: AUC %.6f | CTR %.5f%% | 样本 %d" % (auc_all, ctr_all * 100, len(y)))
vocab = json.load(open(os.path.join(d, "feature_vocab.json")))
id2tok = {}
for f in a.fields.split(","):
    id2tok[f] = {v: k for k, v in vocab[f].items()}

rows = []
for f in a.fields.split(","):
    j = list(fm.features.keys()).index(f)
    print("\n=== %s ===" % f)
    print("%-12s %-10s %-9s %-11s %-11s %s" % ("取值", "样本数", "正例", "CTR", "AUC", "与整体差"))
    for v in np.unique(X[:, j]):
        sel = X[:, j] == v
        n = int(sel.sum()); pos = int(y[sel].sum())
        if n < a.min_n or pos < a.min_pos: continue
        auc = roc_auc_score(y[sel], p[sel])
        tok = id2tok[f].get(int(v), str(v))
        rows.append(dict(field=f, value=tok, n=n, pos=pos, ctr=float(y[sel].mean()), auc=float(auc)))
        print("%-12s %-10d %-9d %-11.5f%% %-11.6f %+.6f" % (
            str(tok)[:12], n, pos, y[sel].mean() * 100, auc, auc - auc_all))
os.makedirs("results", exist_ok=True)
json.dump({"overall": {"auc": float(auc_all), "ctr": float(ctr_all), "n": int(len(y))}, "rows": rows},
          open("results/segments_%s.json" % a.expid, "w"), indent=2)
