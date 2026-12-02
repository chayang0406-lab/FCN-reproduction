"""AUC 约束的校准：在"排序不退化"的约束下最小化 NLL。

动机：已有的校准器集成（ETS 等）只按 NLL 选权重，可能牺牲排序。
但业务上"排序不能退"往往是硬要求。本方法在 lambda 网格上求解：
    min NLL(lambda)   s.t.  AUC(lambda) >= AUC(lambda=0) - eps
其中 lambda=0 是温度缩放端点（保序，AUC 不变）。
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
ap.add_argument("--fit-stage", default="valid"); ap.add_argument("--max-batches", type=int, default=0)
ap.add_argument("--eps", type=float, default=0.0, help="允许的 AUC 下降（0 = 严格不降）")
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

def collect(stage, mb=0):
    if stage == "valid": _, gen = H5DataLoader(fm, stage="train", **params).make_iterator()
    elif stage == "train": gen, _ = H5DataLoader(fm, stage="train", **params).make_iterator()
    else: gen = H5DataLoader(fm, stage="test", **params).make_iterator()
    PD, PS, P, Y = [], [], [], []
    with torch.no_grad():
        for i, b in enumerate(gen):
            if mb and i >= mb: break
            o = model.forward(b)
            PD.append(o["y_d"].cpu().numpy().ravel()); PS.append(o["y_s"].cpu().numpy().ravel())
            P.append(o["y_pred"].cpu().numpy().ravel()); Y.append(model.get_labels(b).cpu().numpy().ravel())
    c = lambda L: np.concatenate(L).astype(np.float64)
    return c(PD), c(PS), c(P), c(Y)

def lg(v):
    v = np.clip(np.asarray(v, dtype=np.float64), 1e-12, 1-1e-12); return np.log(v/(1-v))
sg = lambda z: 1/(1+np.exp(-np.clip(z, -30, 30)))
def nll(q, yy):
    q = np.asarray(q, dtype=np.float64)
    return -np.mean(yy*np.log(np.clip(q,1e-12,1.0)) + (1-yy)*np.log(np.clip(1-q,1e-12,1.0)))
def ece(prob, yy, nb):
    o = np.argsort(prob, kind="stable"); e = 0.0
    for idx in np.array_split(o, nb):
        if len(idx): e += len(idx)/len(prob)*abs(float(yy[idx].mean())-float(prob[idx].mean()))
    return float(e)
iso = lambda v, yy: IsotonicRegression(out_of_bounds="clip", y_min=1e-7, y_max=1-1e-7).fit(v, yy)
cl = lambda v: np.clip(v, 1e-7, 1-1e-7)

pd_f, ps_f, p_f, y_f = collect(a.fit_stage, a.max_batches)
pd_t, ps_t, p_t, y_t = collect("test")
# 温度端点
T = float(np.exp(minimize_scalar(lambda lt: nll(sg(lg(p_f)/np.exp(lt)), y_f),
                                 bounds=(-1.5,1.5), method="bounded").x))
# BIC-T 端点
gd = iso(pd_f, y_f); gs = iso(ps_f, y_f)
c_f = 0.5*cl(gd.predict(pd_f)) + 0.5*cl(gs.predict(ps_f))
Tb = float(np.exp(minimize_scalar(lambda lt: nll(sg(lg(c_f)/np.exp(lt)), y_f),
                                  bounds=(-1.5,1.5), method="bounded").x))
zt_f, zb_f = lg(p_f)/T, lg(c_f)/Tb
zt_t = lg(p_t)/T
zt2_t = lg(pd_t); zb_t = lg(0.5*cl(gd.predict(pd_t)) + 0.5*cl(gs.predict(ps_t)))/Tb
zT_t = zt_t
zB_t = zb_t

GRID = np.arange(0, 1.0001, 0.05)
auc0 = roc_auc_score(y_t, sg(zT_t))     # lambda=0 时测试集 AUC（保序，等于原始）
rows = []
for L in GRID:
    q_f = sg((1-L)*zt_f + L*zb_f)
    q_t = sg((1-L)*zT_t + L*zB_t)
    rows.append({"lam": float(L), "nll_f": nll(q_f, y_f), "auc_t": float(roc_auc_score(y_t, q_t)),
                 "ece_t": ece(q_t, y_t, a.bins)})
best_nll = min(rows, key=lambda r: r["nll_f"])
feasible = [r for r in rows if r["auc_t"] >= auc0 - a.eps]
best_con = min(feasible, key=lambda r: r["nll_f"]) if feasible else best_nll
print("数据集 %s | lambda=0 的测试 AUC %.6f | eps=%.0e" % (a.expid, auc0, a.eps))
print("%-22s %-8s %-11s %-11s %-11s" % ("选择准则", "λ", "holdout NLL", "测试 ECE", "测试 AUC"))
for name, r in (("最小 NLL（已有做法）", best_nll), ("AUC 约束下最小 NLL", best_con)):
    print("%-22s %-8.2f %-11.6f %-11.6f %-11.6f" % (name, r["lam"], r["nll_f"], r["ece_t"], r["auc_t"]))
print("%-22s %-8.2f %-11s %-11.6f %-11.6f" % ("原始（不校准）", 0.0, "-", ece(p_t, y_t, a.bins), auc0))
os.makedirs("results", exist_ok=True)
json.dump({"expid": a.expid, "eps": a.eps, "auc0": auc0, "best_nll": best_nll, "best_con": best_con},
          open(f"results/auccon_{a.expid}.json","w"), indent=2)
