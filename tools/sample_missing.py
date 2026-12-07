"""单条缺失鲁棒性：每条样本独立地以概率 p 丢失字段（模拟超时/缓存未命中的日常情况）。

与"整列故障"（服务挂掉）不同，这种缺失是持续的、分散的，不易察觉但长期存在。
"""
import argparse, json, os, sys
import numpy as np, torch
from sklearn.metrics import roc_auc_score
from fuxictr.utils import load_config
from fuxictr.features import FeatureMap
from fuxictr.pytorch.dataloaders import H5DataLoader

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True); ap.add_argument("--repo", required=True)
ap.add_argument("--expids", required=True)
ap.add_argument("--probs", default="0.2,0.4")
ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--max-test", type=int, default=1000000)
ap.add_argument("--repeats", type=int, default=3)
a = ap.parse_args()
sys.path.insert(0, a.repo)
import src as model_zoo

def run(expid):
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
    rng = np.random.default_rng(11)
    for p in [float(x) for x in a.probs.split(",")]:
        vals = []
        for _ in range(a.repeats):
            mask = rng.random(X.shape) < p        # 每条样本、每个字段独立丢失
            Xm = X.copy(); Xm[mask] = 0
            vals.append(roc_auc_score(y, predict(Xm)))
        res["p%.1f" % p] = float(np.mean(vals))
    return res

rows = {}
for e in a.expids.split(","):
    rows[e] = run(e)
    print("完成:", e, flush=True)
print()
print("%-22s %-10s %-10s %-10s" % ("模型", "完整", "单条缺20%", "单条缺40%"))
for e in a.expids.split(","):
    r = rows[e]
    print("%-22s %-10.6f %-10.6f %-10.6f" % (e, r["full"], r.get("p0.2", 0), r.get("p0.4", 0)))
print("\n降幅（完整 − 缺失）：")
for e in a.expids.split(","):
    r = rows[e]
    print("%-22s %-12.6f %-12.6f" % (e, r["full"] - r.get("p0.2", r["full"]), r["full"] - r.get("p0.4", r["full"])))
os.makedirs("results", exist_ok=True)
json.dump(rows, open("results/sample_missing.json", "w"), indent=2)
