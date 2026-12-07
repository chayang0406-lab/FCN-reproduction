"""P3：决策层收益对比（固定真值参照）。

真值 pi 由**基线模型**在留出集上校准得到，对所有被测模型一致。
比较不同模型在给定成本比 rho 下的期望收益：
    收益 = sum_{rho*p_i > 1} (rho * pi_i - 1)
"""
import argparse, json, os, sys
import numpy as np, torch
from sklearn.isotonic import IsotonicRegression
from fuxictr.utils import load_config
from fuxictr.features import FeatureMap
from fuxictr.pytorch.dataloaders import H5DataLoader

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True); ap.add_argument("--repo", required=True)
ap.add_argument("--expids", required=True)
ap.add_argument("--truth-config", default=None); ap.add_argument("--truth-expid", default=None)
ap.add_argument("--ratios", default="100,200,500,1000")
ap.add_argument("--gpu", type=int, default=0)
a = ap.parse_args()
sys.path.insert(0, a.repo)
import src as model_zoo
cl = lambda v: np.clip(v, 1e-9, 1 - 1e-9)

def load(cfg, expid):
    params = load_config(cfg, expid); params["gpu"] = a.gpu
    d = os.path.join(params["data_root"], params["dataset_id"])
    fm = FeatureMap(params["dataset_id"], d); fm.load(os.path.join(d, "feature_map.json"), params)
    m = getattr(model_zoo, params["model"])(fm, **params)
    m.load_weights(os.path.join(params["model_root"], params["dataset_id"], expid + ".model"))
    m.eval(); m.testing = True
    return m, fm, params

def predict_all(m, fm, params):
    out = {}
    for stage in ("valid", "test"):
        gen = (H5DataLoader(fm, stage="train", **params).make_iterator()[1] if stage == "valid"
               else H5DataLoader(fm, stage="test", **params).make_iterator())
        P, Y = [], []
        with torch.no_grad():
            for b in gen:
                o = m.forward(b)
                P.append(np.asarray(o["y_pred"].cpu().numpy()).reshape(-1))
                Y.append(np.asarray(m.get_labels(b).cpu().numpy()).reshape(-1))
        out[stage] = (np.concatenate(P).astype(np.float64), np.concatenate(Y).astype(np.float64))
    return out

tcfg = a.truth_config or a.config
teid = a.truth_expid or a.expids.split(",")[0]
m, fm, params = load(tcfg, teid)
d_truth = predict_all(m, fm, params)
iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-9, y_max=1-1e-9).fit(
    cl(d_truth["valid"][0]), d_truth["valid"][1])
pi = cl(iso.predict(cl(d_truth["test"][0])))
y_t = d_truth["test"][1]
print("真值参照: %s | 测试 %d 条 | 正例 %d | pi 均值 %.6f" % (teid, len(y_t), int(y_t.sum()), pi.mean()))

res = {}
for e in a.expids.split(","):
    mm, ff, pp = load(a.config, e)
    dd = predict_all(mm, ff, pp)
    p = cl(dd["test"][0])
    res[e] = {}
    for rho in [float(x) for x in a.ratios.split(",")]:
        bid = p > 1.0 / rho
        prof = float((rho * pi[bid] - 1.0).sum())
        res[e][str(rho)] = dict(n=int(bid.sum()), profit=prof, auc=float(0))
    print("完成:", e, flush=True)

print()
print("%-24s %s" % ("模型", "  ".join("rho=%-8s" % r for r in a.ratios.split(","))))
for e in a.expids.split(","):
    print("%-24s %s" % (e, "  ".join("%9.0f" % res[e][str(float(r))]["profit"] for r in a.ratios.split(","))))
print("\n投放次数：")
for e in a.expids.split(","):
    print("%-24s %s" % (e, "  ".join("%9d" % res[e][str(float(r))]["n"] for r in a.ratios.split(","))))
os.makedirs("results", exist_ok=True)
json.dump({"truth": teid, "rows": res}, open("results/decision_cmp.json", "w"), indent=2)
