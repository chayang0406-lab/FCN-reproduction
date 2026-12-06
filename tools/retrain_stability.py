"""P6：重训稳定性——同配置不同种子之间的策略抖动。

真实场景：模型按周期重训，即使配置完全相同，随机种子不同也会让排序发生变化，
进而导致流量分配、出价决策发生抖动。本脚本量化这种抖动。

指标（两两配对）：
  Spearman 秩相关
  Top-K 集合重合度（K = 1% / 5% / 10%）
  决策翻转率（给定阈值，一个模型投/不投与另一个不一致的比例）
  收益差（同一策略在两组预测下的期望收益）
"""
import argparse, itertools, json, os, sys
import numpy as np, torch
from scipy.stats import spearmanr
from fuxictr.utils import load_config
from fuxictr.features import FeatureMap
from fuxictr.pytorch.dataloaders import H5DataLoader

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True); ap.add_argument("--repo", required=True)
ap.add_argument("--expids", required=True); ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--max-test", type=int, default=1000000)
ap.add_argument("--ks", default="0.01,0.05,0.10")
ap.add_argument("--threshold", type=float, default=0.005)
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
preds = {}
for e in expids:
    p, y = get_preds(e)
    if a.max_test and len(y) > a.max_test:
        idx = np.random.default_rng(0).choice(len(y), a.max_test, replace=False)
        p, y = p[idx], y[idx]
    preds[e] = p
y = y[:len(list(preds.values())[0])]
print("测试样本 %d | 模型数 %d | 决策阈值 %.4f" % (len(y), len(expids), a.threshold))

pairs = list(itertools.combinations(expids, 2))
print("%-22s %-10s %-10s %-10s %-12s" % ("模型对", "Spearman", "Top1%重合", "Top5%重合", "决策翻转率"))
rows = []
for x, z in pairs:
    px, pz = preds[x], preds[z]
    rho = spearmanr(px, pz).statistic
    ov = []
    for k in [float(t) for t in a.ks.split(",")]:
        n = int(len(px) * k)
        sx = np.argpartition(-px, n)[:n]; sz = np.argpartition(-pz, n)[:n]
        ov.append(len(np.intersect1d(sx, sz)) / n)
    bx, bz = px > a.threshold, pz > a.threshold
    flip = float(np.mean(bx != bz))
    rows.append(dict(pair="%s|%s" % (x, z), spearman=float(rho), topk=ov, flip=flip))
    print("%-22s %-10.5f %-10.4f %-10.4f %-12.4f" % (
        "%s/%s" % (x[-6:], z[-6:]), rho, ov[0], ov[1], flip))

print("\n汇总（%d 对）:" % len(rows))
print("  Spearman 均值 %.5f（最小 %.5f）" % (np.mean([r["spearman"] for r in rows]), np.min([r["spearman"] for r in rows])))
for i, k in enumerate(a.ks.split(",")):
    vals = [r["topk"][i] for r in rows]
    print("  Top%-4s 重合 均值 %.4f（最小 %.4f）" % (k, np.mean(vals), np.min(vals)))
print("  决策翻转率 均值 %.4f（最大 %.4f）" % (np.mean([r["flip"] for r in rows]), np.max([r["flip"] for r in rows])))
os.makedirs("results", exist_ok=True)
json.dump(rows, open("results/stability.json", "w"), indent=2)
