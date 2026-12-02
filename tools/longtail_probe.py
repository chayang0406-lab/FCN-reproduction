"""长尾 / 冷启动问题：按训练集中该特征值的出现频次分桶，测各桶的性能。

问题来源：新广告与长尾广告曝光稀疏，embedding 学不准（KR 2025 综述、
IEEE 2026 召回式特征研究均指出）。本脚本量化"频次 → 性能"的衰减曲线。
"""
import argparse, json, os, sys
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score
from fuxictr.utils import load_config
from fuxictr.features import FeatureMap
from fuxictr.pytorch.dataloaders import H5DataLoader

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True); ap.add_argument("--expid", required=True)
ap.add_argument("--repo", required=True); ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--field", required=True, help="用于统计频次的字段")
ap.add_argument("--bins", default="1,2-5,6-20,21-100,101+")
a = ap.parse_args()
sys.path.insert(0, a.repo)
import src as model_zoo
params = load_config(a.config, a.expid); params["gpu"] = a.gpu
d = os.path.join(params["data_root"], params["dataset_id"])
fm = FeatureMap(params["dataset_id"], d); fm.load(os.path.join(d, "feature_map.json"), params)
model = getattr(model_zoo, params["model"])(fm, **params)
model.load_weights(os.path.join(params["model_root"], params["dataset_id"], a.expid + ".model"))
model.eval(); model.testing = True
col = fm.get_column_index(a.field)

def collect(stage, mb=0):
    if stage == "train": gen, _ = H5DataLoader(fm, stage="train", **params).make_iterator()
    elif stage == "valid": _, gen = H5DataLoader(fm, stage="train", **params).make_iterator()
    else: gen = H5DataLoader(fm, stage="test", **params).make_iterator()
    P, Y, G = [], [], []
    with torch.no_grad():
        for i, b in enumerate(gen):
            if mb and i >= mb: break
            o = model.forward(b)
            P.append(o["y_pred"].cpu().numpy().ravel()); Y.append(model.get_labels(b).cpu().numpy().ravel())
            G.append(b[:, col].cpu().numpy().astype("int64"))
    return (np.concatenate(P).astype(np.float64), np.concatenate(Y).astype(np.float64), np.concatenate(G))

# 训练集频次
_, _, g_tr = collect("train", 400)
cnt = pd.Series(g_tr).value_counts()
print("字段 %s：训练集中不同取值 %d 个，前 1%% 占样本 %.1f%%" % (
    a.field, len(cnt), cnt.head(max(1, len(cnt)//100)).sum()/len(g_tr)*100))

p_t, y_t, g_t = collect("test")
freq = pd.Series(g_t).map(cnt).fillna(0).values.astype(int)
ranges = [("1", 1, 1), ("2-5", 2, 5), ("6-20", 6, 20), ("21-100", 21, 100), ("101+", 101, 10**9)]
print("%-8s %-10s %-10s %-10s %-10s" % ("频次桶", "样本数", "占比", "AUC", "ECE"))
rows = []
for name, lo, hi in ranges:
    m = (freq >= lo) & (freq <= hi)
    if m.sum() < 100: continue
    auc = float(roc_auc_score(y_t[m], p_t[m]))
    base = float(y_t[m].mean())
    o = np.argsort(p_t[m], kind="stable"); e = 0.0
    for idx in np.array_split(o, 10):
        if len(idx): e += len(idx)/len(o)*abs(float(y_t[m][idx].mean())-float(p_t[m][idx].mean()))
    rows.append({"bucket": name, "n": int(m.sum()), "frac": float(m.mean()), "base": base, "auc": auc, "ece": e})
    print("%-8s %-10d %-10.1f%% %-10.4f %-10.5f" % (name, m.sum(), m.mean()*100, auc, e))
if rows:
    head = rows[-1]; tail = rows[0]
    print("头尾差距：AUC %.4f vs %.4f（差 %.4f）| 基准率 %.4f vs %.4f" % (
        head["auc"], tail["auc"], head["auc"]-tail["auc"], head["base"], tail["base"]))
os.makedirs("results", exist_ok=True)
json.dump({"expid": a.expid, "field": a.field, "rows": rows},
          open(f"results/longtail_{a.expid}_{a.field}.json","w"), indent=2)
