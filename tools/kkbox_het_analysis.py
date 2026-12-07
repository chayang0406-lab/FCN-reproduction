"""KKBox 异质采样分析：city=1 段（w=0.10）vs 其余段（w=0.02）。"""
import argparse, json, os, sys
import numpy as np, torch
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
from fuxictr.utils import load_config
from fuxictr.features import FeatureMap
from fuxictr.pytorch.dataloaders import H5DataLoader

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True); ap.add_argument("--expid", required=True)
ap.add_argument("--repo", required=True); ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--city-a", type=str, default="1")
ap.add_argument("--w-a", type=float, default=0.10); ap.add_argument("--w-b", type=float, default=0.02)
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
col = fm.get_column_index("city")
# 从 vocab 找出 "1" 对应的 id
vocab = json.load(open(os.path.join(d, "feature_vocab.json")))["city"]
cid = int(vocab[a.city_a])
print("city='%s' 对应 id=%d" % (a.city_a, cid))

def collect(stage):
    if stage == "valid": _, gen = H5DataLoader(fm, stage="train", **params).make_iterator()
    else: gen = H5DataLoader(fm, stage="test", **params).make_iterator()
    P, Y, G = [], [], []
    with torch.no_grad():
        for b in gen:
            o = model.forward(b)
            P.append(o["y_pred"].cpu().numpy().ravel()); Y.append(model.get_labels(b).cpu().numpy().ravel())
            G.append(b[:, col].cpu().numpy().astype("int64"))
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
sv = g_v == cid; st = g_t == cid
print("测试集：A段 %d (%.1f%%) | B段 %d (%.1f%%)" % (st.sum(), st.mean()*100, (~st).sum(), (1-st.mean())*100))
print("基准率：A %.4f | B %.4f" % (y_t[st].mean(), y_t[~st].mean()))
print("预测均值：A %.4f | B %.4f" % (p_t[st].mean(), p_t[~st].mean()))

rows = {}
def add(n, q):
    rows[n] = {"ece": ece(q, y_t, a.bins), "brier": float(np.mean((q-y_t)**2)),
               "auc": float(roc_auc_score(y_t, q)), "mean": float(q.mean())}
add("原始（未修正）", p_t)
add("全局修正 w=0.10", wcorrect(p_t, a.w_a))
add("全局修正 w=0.05", wcorrect(p_t, 0.05))
qs = np.empty_like(p_t)
qs[st] = wcorrect(p_t[st], a.w_a); qs[~st] = wcorrect(p_t[~st], a.w_b)
add("分段修正（各段真实 w）", qs)
g = iso(p_v, y_v); add("等渗（全局）", cl(g.predict(p_t)))
q_seg = cl(g.predict(p_t)).copy()
for flag in (True, False):
    mv, mt = sv == flag, st == flag
    if mv.sum() > 500:
        gi = iso(p_v[mv], y_v[mv]); q_seg[mt] = cl(gi.predict(p_t[mt]))
add("分段等渗（A/B 各自）", q_seg)

print("\n%-28s %-10s %-10s %-10s %-10s" % ("方法", "ECE", "Brier", "AUC", "预测均值"))
for k, v in rows.items():
    print("%-28s %-10.5f %-10.5f %-10.5f %-10.5f" % (k, v["ece"], v["brier"], v["auc"], v["mean"]))
print("\n分段等渗 − 全局等渗：ΔAUC %+.6f | ΔECE %+.5f" % (
    rows["分段等渗（A/B 各自）"]["auc"] - rows["等渗（全局）"]["auc"],
    rows["分段等渗（A/B 各自）"]["ece"] - rows["等渗（全局）"]["ece"]))
os.makedirs("results", exist_ok=True)
json.dump(rows, open(f"results/kkboxhet_{a.expid}.json","w"), indent=2)
