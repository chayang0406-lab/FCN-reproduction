"""负采样后的概率校正：解析公式 vs 事后校准。

问题：工业界对负样本降采样以加速训练，但这会把概率整体抬高。
已知修正公式 p = w·p'/(w·p' + 1 - p')，其中 w 为负样本保留率。
本脚本检验：
  1. 公式是否能恢复概率（用真 w）
  2. w 估错时有多严重
  3. **不告诉 w，只用事后校准能否达到同样效果**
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
ap.add_argument("--w-true", type=float, default=0.1)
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

def collect(stage):
    if stage == "valid": _, gen = H5DataLoader(fm, stage="train", **params).make_iterator()
    else: gen = H5DataLoader(fm, stage="test", **params).make_iterator()
    P, Y = [], []
    with torch.no_grad():
        for b in gen:
            o = model.forward(b)
            P.append(o["y_pred"].cpu().numpy().ravel()); Y.append(model.get_labels(b).cpu().numpy().ravel())
    c = lambda L: np.concatenate(L).astype(np.float64)
    return c(P), c(Y)

def lg(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1-1e-12); return np.log(p/(1-p))
sg = lambda z: 1/(1+np.exp(-np.clip(z, -30, 30)))
def nll(q, y):
    q = np.asarray(q, dtype=np.float64)
    return -np.mean(y*np.log(np.clip(q,1e-12,1.0)) + (1-y)*np.log(np.clip(1-q,1e-12,1.0)))
def ece(prob, y, nb):
    o = np.argsort(prob, kind="stable"); e = 0.0
    for idx in np.array_split(o, nb):
        if len(idx): e += len(idx)/len(prob)*abs(float(y[idx].mean())-float(prob[idx].mean()))
    return float(e)
iso = lambda p_, y_: IsotonicRegression(out_of_bounds="clip", y_min=1e-7, y_max=1-1e-7).fit(p_, y_)
cl = lambda v: np.clip(v, 1e-7, 1-1e-7)
def wcorrect(p, w):
    p = np.clip(p, 1e-9, 1-1e-9)
    return w*p/(w*p + 1 - p)

p_v, y_v = collect("valid"); p_t, y_t = collect("test")
print("预测均值: valid %.4f | test %.4f | 真实 test 基准率 %.4f" % (p_v.mean(), p_t.mean(), y_t.mean()))

rows = {}
def add(name, q, extra=None):
    rows[name] = {"ece": ece(q, y_t, a.bins), "brier": float(np.mean((q-y_t)**2)),
                  "auc": float(roc_auc_score(y_t, q)), "mean": float(q.mean())}
add("raw（未修正）", p_t)
add("解析修正 w=%.2f（真值）" % a.w_true, wcorrect(p_t, a.w_true))
for wrong in (0.05, 0.2):
    add("解析修正 w=%.2f（估错）" % wrong, wcorrect(p_t, wrong))
# 事后校准（不知道 w）
g = iso(p_v, y_v); add("等渗（不知 w）", cl(g.predict(p_t)))
T = float(np.exp(minimize_scalar(lambda lt: nll(sg(lg(p_v)/np.exp(lt)), y_v),
                                 bounds=(-3,3), method="bounded").x))
add("温度缩放（不知 w）", sg(lg(p_t)/T))
# 先修正再校准
pc_v, pc_t = wcorrect(p_v, a.w_true), wcorrect(p_t, a.w_true)
g2 = iso(pc_v, y_v); add("解析修正 + 等渗", cl(g2.predict(pc_t)))
# 用少量全量样本估计 w：由预测均值反解
# mean(w*p/(w*p+1-p)) = base => 数值求解
def solve_w(p, base):
    from scipy.optimize import brentq
    f = lambda w: wcorrect(p, w).mean() - base
    try: return float(brentq(f, 1e-4, 1.0))
    except Exception: return None
# 假设有一个 1000 条的全量样本可用（此处用 test 的子集估计基准率，仅作演示）
rng = np.random.default_rng(0); sub = rng.choice(len(y_t), 1000, replace=False)
base_hat = float(y_t[sub].mean())
w_hat = solve_w(p_t, base_hat)
if w_hat: add("解析修正 w=%.3f（从 1000 条全量样本反解）" % w_hat, wcorrect(p_t, w_hat))

print("\n%-38s %-10s %-10s %-10s %-10s" % ("方法", "ECE", "Brier", "AUC", "预测均值"))
for k, v in rows.items():
    print("%-38s %-10.5f %-10.5f %-10.5f %-10.5f" % (k, v["ece"], v["brier"], v["auc"], v["mean"]))
os.makedirs("results", exist_ok=True)
json.dump({"expid": a.expid, "w_true": a.w_true, "rows": rows},
          open(f"results/down_{a.expid}.json","w"), indent=2)
