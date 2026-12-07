"""对比不同训练方式在"特征缺失"场景下的鲁棒性。

对每个模型计算：
  完整特征 AUC
  缺失指定字段后的 AUC
  鲁棒性损失 = 完整 − 缺失（越小越好）
"""
import argparse, json, os, sys
import numpy as np, torch
from sklearn.metrics import roc_auc_score
from fuxictr.utils import load_config
from fuxictr.features import FeatureMap
from fuxictr.pytorch.dataloaders import H5DataLoader

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True); ap.add_argument("--repo", required=True)
ap.add_argument("--expids", required=True, help="逗号分隔")
ap.add_argument("--fields", default="slotid,useragent,adexchange,slotprice")
ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--max-test", type=int, default=200000)
a = ap.parse_args()
sys.path.insert(0, a.repo)
import src as model_zoo

def evaluate(expid, fields):
    params = load_config(a.config, expid); params["gpu"] = a.gpu
    d = os.path.join(params["data_root"], params["dataset_id"])
    fm = FeatureMap(params["dataset_id"], d); fm.load(os.path.join(d, "feature_map.json"), params)
    model = getattr(model_zoo, params["model"])(fm, **params)
    model.load_weights(os.path.join(params["model_root"], params["dataset_id"], expid + ".model"))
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
    res = {"full": float(roc_auc_score(y, predict(X)))}
    for f in fields:
        j = fm.get_column_index(f)
        Xm = X.copy(); Xm[:, j] = 0
        res["miss_" + f] = float(roc_auc_score(y, predict(Xm)))
    return res

fields = a.fields.split(",")
expids = a.expids.split(",")
rows = {}
for e in expids:
    rows[e] = evaluate(e, fields)
    print("完成:", e, flush=True)

print("\n%-22s %-10s %-10s %-10s" % ("模型", "完整", "缺slotid", "缺useragent"))
for e in expids:
    r = rows[e]
    print("%-22s %-10.6f %-10.6f %-10.6f" % (e, r["full"], r.get("miss_slotid", float("nan")),
                                             r.get("miss_useragent", float("nan"))))
print("\n鲁棒性损失（完整 − 缺失，越小越好）：")
print("%-22s %-12s %-12s %-12s" % ("模型", "slotid", "useragent", "adexchange"))
for e in expids:
    r = rows[e]
    print("%-22s %-12.6f %-12.6f %-12.6f" % (
        e, r["full"]-r.get("miss_slotid", r["full"]), r["full"]-r.get("miss_useragent", r["full"]),
        r["full"]-r.get("miss_adexchange", r["full"])))
os.makedirs("results", exist_ok=True)
json.dump(rows, open("results/robust_compare.json", "w"), indent=2)
