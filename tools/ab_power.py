"""E4：在线 A/B 的样本量需求。

真实问题：模型改进通常只有 0.001 量级的 AUC 提升，
在线 A/B 需要多少曝光才能以 80% 功效检出？

做法：对测试集做不同规模的 bootstrap，实测 AUC 估计的标准误随样本量的变化，
再用两样本检验公式反推所需曝光量：
    SE_diff = sqrt(2) * SE(n)
    N 需求：两个模型各 n 条，要求 (Δ / SE_diff)^2 >= (z_{1-α/2}+z_{1-β})^2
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
ap.add_argument("--sizes", default="10000,50000,200000,500000,1000000")
ap.add_argument("--repeats", type=int, default=30)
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
P, Y = [], []
with torch.no_grad():
    for b in gen:
        o = model.forward(b)
        P.append(np.asarray(o["y_pred"].cpu().numpy()).reshape(-1))
        Y.append(np.asarray(model.get_labels(b).cpu().numpy()).reshape(-1))
p = np.concatenate(P).astype(np.float64); y = np.concatenate(Y).astype(np.float64)
print("测试集 %d 条 | 正例 %d | 全量 AUC %.6f" % (len(y), int(y.sum()), roc_auc_score(y, p)))

rng = np.random.default_rng(0)
z = 1.959964 + 0.8416212          # α=0.05 双侧 + 80% 功效
rows = {}
print("%-12s %-14s %-16s %-18s" % ("样本量", "AUC 标准误", "检出 Δ=0.001 所需", "等价曝光量"))
for n in [int(x) for x in a.sizes.split(",")]:
    if n > len(y): break
    aucs = []
    for _ in range(a.repeats):
        idx = rng.choice(len(y), n, replace=False)
        if y[idx].sum() < 10: continue
        aucs.append(roc_auc_score(y[idx], p[idx]))
    se = float(np.std(aucs, ddof=1))
    se_target = 0.001 / (z * np.sqrt(2))          # 目标标准误
    need = n * (se / se_target) ** 2              # 按 se ∝ 1/sqrt(n) 外推
    rows[n] = dict(se=se, need=float(need))
    print("%-12d %-14.6f %-16.0f %-18.1f" % (n, se, need, need / len(y)))
os.makedirs("results", exist_ok=True)
json.dump({"expid": a.expid, "n_test": int(len(y)), "rows": rows},
          open("results/abpower_%s.json" % a.expid, "w"), indent=2)
