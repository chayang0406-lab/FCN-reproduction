"""P3：阈值决策下的收益损失（期望收益口径）。

真实场景：每次投放成本为 1，一次点击价值为 rho。最优决策：rho * p > 1 即投放。

为消除单次点击的随机性，用留出集估计的真实点击率 pi 计算**期望收益**：
    期望收益 = sum_{bid} (rho * pi_i - 1)

比较 raw / calibrated 两种 pCTR 来源相对"按 pi 决策"的收益损失。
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
ap.add_argument("--ratios", default="50,100,200,500,1000,2000")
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
    if stage == "valid":
        _, gen = H5DataLoader(fm, stage="train", **params).make_iterator()
    else:
        gen = H5DataLoader(fm, stage="test", **params).make_iterator()
    P, Y = [], []
    with torch.no_grad():
        for b in gen:
            o = model.forward(b)
            P.append(np.asarray(o["y_pred"].cpu().numpy()).reshape(-1))
            Y.append(np.asarray(model.get_labels(b).cpu().numpy()).reshape(-1))
    return np.concatenate(P).astype(np.float64), np.concatenate(Y).astype(np.float64)

p_v, y_v = collect("valid"); p_t, y_t = collect("test")
cl = lambda v: np.clip(v, 1e-9, 1 - 1e-9)
# 交叉拟合：一半估计真值，另一半拟合校准器，避免循环论证
rng = np.random.default_rng(0)
perm = rng.permutation(len(p_v)); h = len(p_v) // 2
A, B = perm[:h], perm[h:]
iso_A = IsotonicRegression(out_of_bounds="clip", y_min=1e-9, y_max=1-1e-9).fit(cl(p_v[A]), y_v[A])
iso_B = IsotonicRegression(out_of_bounds="clip", y_min=1e-9, y_max=1-1e-9).fit(cl(p_v[B]), y_v[B])
pi = cl(0.5 * (iso_A.predict(cl(p_t)) + iso_B.predict(cl(p_t))))   # 真值估计（两折平均）
raw = cl(p_t)
cal = cl(0.5 * (iso_A.predict(raw) + iso_B.predict(raw)))          # 校准后（同两折平均）
print("校准器与真值估计使用同一组拟合（ranking 相同、刻度不同）——这是本实验要考察的点")

print("测试样本 %d | 真实正例 %d | 估计 CTR 均值 %.6f | 原始均值 %.6f" % (
    len(y_t), int(y_t.sum()), pi.mean(), raw.mean()))
print("%-8s %-12s %-10s %-16s %-12s" % ("rho", "决策依据", "投放次数", "期望收益", "相对最优"))
rows = {}
for rho in [float(x) for x in a.ratios.split(",")]:
    opt_bid = rho * pi > 1.0
    opt_profit = float((rho * pi[opt_bid] - 1.0).sum())
    rows[str(rho)] = {"optimal": {"n": int(opt_bid.sum()), "profit": opt_profit}}
    print("%-8.0f %-12s %-10d %-16.1f %-12s" % (rho, "按 pi（最优）", opt_bid.sum(), opt_profit, "—"))
    for name, p in (("raw", raw), ("calibrated", cal)):
        bid = p > 1.0 / rho
        prof = float((rho * pi[bid] - 1.0).sum())
        rows[str(rho)][name] = {"n": int(bid.sum()), "profit": prof}
        loss = (opt_profit - prof) / abs(opt_profit) * 100 if opt_profit else float("nan")
        print("%-8s %-12s %-10d %-16.1f %+.1f%%" % ("", name, bid.sum(), prof, -loss))
    print()
os.makedirs("results", exist_ok=True)
json.dump({"expid": a.expid, "rows": rows}, open("results/profit_%s.json" % a.expid, "w"), indent=2)
