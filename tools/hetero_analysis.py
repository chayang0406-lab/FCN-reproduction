"""异质负采样下的概率校正。

场景：不同分段的负样本保留率不同（M 段 w=0.10、F 段 w=0.02）。
已知公式假设全局统一 w，此时会失效。检验：
  1. 用聚合 w 的全局修正
  2. 用各段真实 w 的分段修正
  3. 事后等渗（不需要任何 w）
"""
import argparse, json, os, sys
import numpy as np, torch
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
from fuxictr.utils import load_config
from fuxictr.features import FeatureMap
from fuxictr.pytorch.dataloaders import H5DataLoader

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True); ap.add_argument("--expid", required=True)
ap.add_argument("--repo", required=True); ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--w-m", type=float, default=0.10); ap.add_argument("--w-f", type=float, default=0.02)
ap.add_argument("--bins", type=int, default=10)
a = ap.parse_args()
sys.path.insert(0, a.repo)
import src as model_zoo
params = load_config(a.config, a.expid); params["gpu"] = a.gpu
d = os.path.join(params["data_root"], params["dataset_id"])
fm = FeatureMap(params["dataset_id"], d); fm.load(os.path.join(d, "feature_map.json"), params)
model = getattr(model_zoo, params["model"])(fm, **params)
model.load_weights(os.path.join(params["model_root"], params["dataset_id"], a.expid + ".model"))
model.eval(); model.testing = True
gcol = fm.get_column_index("gender")
gm = fm.features["gender"]["vocab"] if "vocab" in fm.features["gender"] else None

def collect(stage):
    if stage == "valid": _, gen = H5DataLoader(fm, stage="train", **params).make_iterator()
    else: gen = H5DataLoader(fm, stage="test", **params).make_iterator()
    P, Y, G = [], [], []
    with torch.no_grad():
        for b in gen:
            o = model.forward(b)
            P.append(o["y_pred"].cpu().numpy().ravel()); Y.append(model.get_labels(b).cpu().numpy().ravel())
            G.append(b[:, gcol].cpu().numpy().astype("int64"))
    c = lambda L: np.concatenate(L).astype(np.float64)
    return c(P), c(Y), c(G)

def ece(prob, y, nb):
    o = np.argsort(prob, kind="stable"); e = 0.0
    for idx in np.array_split(o, nb):
        if len(idx): e += len(idx)/len(prob)*abs(float(y[idx].mean())-float(prob[idx].mean()))
    return float(e)
iso = lambda p_, y_: IsotonicRegression(out_of_bounds="clip", y_min=1e-7, y_max=1-1e-7).fit(p_, y_)
cl = lambda v: np.clip(v, 1e-7, 1-1e-7)
def wcorrect(p, w):
    p = np.clip(p, 1e-9, 1-1e-9); return w*p/(w*p + 1 - p)

p_v, y_v, g_v = collect("valid"); p_t, y_t, g_t = collect("test")
# 确定哪个 id 对应 M / F（用基准率判断：M 段基准率 0.5730、F 段 0.5896）
ids = np.unique(g_t)
rates = {int(i): float(y_t[g_t == i].mean()) for i in ids}
print("gender 取值:", {k: round(v, 4) for k, v in rates.items()})
# 约定：取基准率较低者为 M（w=0.10），较高者为 F（w=0.02）
sort_ids = sorted(rates, key=lambda i: rates[i])
id_M, id_F = sort_ids[0], sort_ids[-1]
print("判定: id=%d 为 M(w=%.2f)，id=%d 为 F(w=%.2f)" % (id_M, a.w_m, id_F, a.w_f))

rows = {}
def add(name, q):
    rows[name] = {"ece": ece(q, y_t, a.bins), "brier": float(np.mean((q-y_t)**2)),
                  "auc": float(roc_auc_score(y_t, q)), "mean": float(q.mean())}
add("原始（未修正）", p_t)
add("全局修正 w=0.10（假设统一）", wcorrect(p_t, a.w_m))
add("全局修正 w=0.08（聚合值）", wcorrect(p_t, 0.08))
qs = np.empty_like(p_t)
for i, w in ((id_M, a.w_m), (id_F, a.w_f)):
    m = g_t == i
    qs[m] = wcorrect(p_t[m], w)
add("分段修正（各段真实 w）", qs)
g = iso(p_v, y_v); add("等渗（不知 w）", cl(g.predict(p_t)))
# 分段等渗：每段各自拟合
qv = p_v; yv = y_v
q_seg = np.empty_like(p_t)
for i, w in ((id_M, a.w_m), (id_F, a.w_f)):
    mv, mt = g_v == i, g_t == i
    if mv.sum() > 100:
        gi = iso(p_v[mv], y_v[mv]); q_seg[mt] = cl(gi.predict(p_t[mt]))
add("分段等渗（各段各自校准）", q_seg)

print("\n%-32s %-10s %-10s %-10s %-10s" % ("方法", "ECE", "Brier", "AUC", "预测均值"))
for k, v in rows.items():
    print("%-32s %-10.5f %-10.5f %-10.5f %-10.5f" % (k, v["ece"], v["brier"], v["auc"], v["mean"]))
os.makedirs("results", exist_ok=True)
json.dump({"expid": a.expid, "w_m": a.w_m, "w_f": a.w_f, "rows": rows},
          open(f"results/hetero_{a.expid}.json","w"), indent=2)
