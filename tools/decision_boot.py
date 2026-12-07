"""P3：决策层收益差异是否可测（bootstrap 置信区间）。

用真实点击计算收益，对测试集做 bootstrap 重采样，给出"raw 决策 vs 校准决策"
收益差的 95% 置信区间。若区间覆盖 0，说明在此数据规模下无法区分。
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
ap.add_argument("--ratios", default="100,200,500")
ap.add_argument("--boot", type=int, default=200)
a = ap.parse_args()
sys.path.insert(0, a.repo)
import src as model_zoo
params = load_config(a.config, a.expid); params["gpu"] = a.gpu
d = os.path.join(params["data_root"], params["dataset_id"])
fm = FeatureMap(params["dataset_id"], d); fm.load(os.path.join(d, "feature_map.json"), params)
m = getattr(model_zoo, params["model"])(fm, **params)
m.load_weights(os.path.join(params["model_root"], params["dataset_id"], a.expid + ".model"))
m.eval(); m.testing = True

def collect(stage):
    gen = (H5DataLoader(fm, stage="train", **params).make_iterator()[1] if stage == "valid"
           else H5DataLoader(fm, stage="test", **params).make_iterator())
    P, Y = [], []
    with torch.no_grad():
        for b in gen:
            o = m.forward(b)
            P.append(np.asarray(o["y_pred"].cpu().numpy()).reshape(-1))
            Y.append(np.asarray(m.get_labels(b).cpu().numpy()).reshape(-1))
    return np.concatenate(P).astype(np.float64), np.concatenate(Y).astype(np.float64)

p_v, y_v = collect("valid"); p_t, y_t = collect("test")
cl = lambda v: np.clip(v, 1e-9, 1 - 1e-9)
iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-9, y_max=1-1e-9).fit(cl(p_v), y_v)
raw = cl(p_t); cal = cl(iso.predict(raw))
rng = np.random.default_rng(0)
print("测试 %d 条 | 正例 %d" % (len(y_t), int(y_t.sum())))
print("%-6s %-16s %-16s %-24s" % ("rho", "raw 收益", "校准收益", "差值 95% CI"))
for rho in [float(x) for x in a.ratios.split(",")]:
    thr = 1.0 / rho
    b_raw = raw > thr; b_cal = cal > thr
    w_raw = np.where(b_raw, rho * y_t - 1.0, 0.0)
    w_cal = np.where(b_cal, rho * y_t - 1.0, 0.0)
    pr, pc = w_raw.sum(), w_cal.sum()
    diffs = np.empty(a.boot)
    n = len(y_t)
    for i in range(a.boot):
        idx = rng.integers(0, n, n)
        diffs[i] = w_cal[idx].sum() - w_raw[idx].sum()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    flag = "含 0（不可区分）" if lo <= 0 <= hi else "可区分"
    print("%-6.0f %-16.1f %-16.1f [%8.1f, %8.1f]  %s" % (rho, pr, pc, lo, hi, flag))
