"""E1（改进版）：流量分配效率。

真实系统中 pCTR 的主要用途是按 eCPM 排序分配流量。
若 pCTR 有误差，被选中的曝光集合会偏离"真实点击率最高的那批"，
导致平台把流量分给了较差的曝光 —— 这部分损失 AUC 无法反映。

指标（对每个 Top-K 比例）：
  期望点击捕获率 = 选中集合的 Σ真实CTR / 最优集合的 Σ真实CTR
  重叠率         = |选中 ∩ 最优| / K
"""
import argparse, json, os, sys
import numpy as np, torch
from sklearn.isotonic import IsotonicRegression
from fuxictr.utils import load_config
from fuxictr.features import FeatureMap
from fuxictr.pytorch.dataloaders import H5DataLoader

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True); ap.add_argument("--expid", required=True)
ap.add_argument("--repo", required=True); ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--ks", default="0.01,0.05,0.10,0.20")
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

def collect(stage):
    if stage == "valid": _, gen = H5DataLoader(fm, stage="train", **params).make_iterator()
    else: gen = H5DataLoader(fm, stage="test", **params).make_iterator()
    P, Y = [], []
    with torch.no_grad():
        for b in gen:
            o = model.forward(b)
            P.append(np.asarray(o["y_pred"].cpu().numpy()).reshape(-1))
            Y.append(np.asarray(model.get_labels(b).cpu().numpy()).reshape(-1))
    return np.concatenate(P).astype(np.float64), np.concatenate(Y).astype(np.float64)

cl = lambda v: np.clip(v, 1e-9, 1 - 1e-9)
iso = lambda p_, y_: IsotonicRegression(out_of_bounds="clip", y_min=1e-9, y_max=1-1e-9).fit(p_, y_)
p_v, y_v = collect("valid"); p_t, y_t = collect("test")
if a.max_test and len(y_t) > a.max_test:
    idx = np.random.default_rng(0).choice(len(y_t), a.max_test, replace=False)
    p_t, y_t = p_t[idx], y_t[idx]

truth = cl(iso(p_v, y_v).predict(p_t))
cands = {"raw": cl(p_t), "calibrated": truth}
print("样本 %d | 真实CTR均值 %.6f | 原始均值 %.6f" % (len(y_t), truth.mean(), p_t.mean()))
print("%-12s %-7s %-14s %-12s" % ("pCTR来源", "Top-K", "点击捕获率", "重叠率"))
rows = {}
for name, p in cands.items():
    rows[name] = {}
    for k in [float(x) for x in a.ks.split(",")]:
        n = int(len(p) * k)
        sel_model = np.argpartition(-p, n)[:n]
        sel_true = np.argpartition(-truth, n)[:n]
        cap = truth[sel_model].sum() / max(truth[sel_true].sum(), 1e-12)
        ov = len(np.intersect1d(sel_model, sel_true)) / n
        rows[name][str(k)] = dict(capture=float(cap), overlap=float(ov))
        print("%-12s %-7.2f %-14.6f %-12.4f" % (name, k, cap, ov))
os.makedirs("results", exist_ok=True)
json.dump({"expid": a.expid, "rows": rows}, open("results/alloc_%s.json" % a.expid, "w"), indent=2)
