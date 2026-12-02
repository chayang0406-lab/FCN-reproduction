"""决策层评估：校准器在竞价决策下的利润，与 ECE 排序是否一致。

设定（单槽第二价格、价值 v=1）：
  bid_i = p̂_i
  价格 m_i ~ Uniform(0, M)，与点击独立
  成交则利润 = y_i − m_i
期望利润（对 m 求期望）：Π(p̂) = Σ_i (1/M) [ π_i·x_i − x_i²/2 ],  x_i = min(p̂_i, M)
最优（真实报价）= 用真实 CTR π_i 出价。

真值 π 用"在 valid 的一半上拟合的 isotonic"估计，校准器在另一半上拟合，
避免用同一份数据既当真值又当预测。
"""
import argparse, json, os, sys
import numpy as np, torch
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from fuxictr.utils import load_config
from fuxictr.features import FeatureMap
from fuxictr.pytorch.dataloaders import H5DataLoader

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True); ap.add_argument("--expid", required=True)
ap.add_argument("--repo", required=True); ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--fit-stage", default="valid"); ap.add_argument("--max-batches", type=int, default=0)
ap.add_argument("--price-mult", type=float, default=2.0, help="M = 该倍数 × 平均真值")
ap.add_argument("--bins", type=int, default=20)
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

def profit(bid, pi, y, M):
    """解析期望利润 + 蒙特卡洛实现利润（两次独立价格抽样取均值）。"""
    x = np.clip(bid, 0, M)
    exp_profit = float(np.mean(pi*x - 0.5*x*x)/M)
    rng = np.random.default_rng(0)
    real = []
    for _ in range(2):
        m = rng.uniform(0, M, size=len(bid))
        win = bid >= m
        real.append(float(np.sum((y - m)*win))/len(bid))
    return exp_profit, float(np.mean(real))

pd_t, ps_t, p_t, y_t = collect("test")
# 真值：在 valid 的一半上拟合 isotonic
if a.fit_stage == "valid":
    pd_f, ps_f, p_f, y_f = collect("valid")
else:
    pd_f, ps_f, p_f, y_f = collect("train", a.max_batches)
n = len(y_f); perm = np.random.default_rng(123).permutation(n)
V1, V2 = perm[:n//2], perm[n//2:]
g_true = iso(p_f[V1], y_f[V1])
pi = cl(g_true.predict(p_t))                  # 真值估计
M = a.price_mult * float(pi.mean())

# 校准器在 V2 上拟合
gi = iso(p_f[V2], y_f[V2])
T = float(np.exp(minimize_scalar(lambda lt: nll(sg(lg(p_f[V2])/np.exp(lt)), y_f[V2]),
                                 bounds=(-1.5,1.5), method="bounded").x))
gd = iso(pd_f[V2], y_f[V2]); gs = iso(ps_f[V2], y_f[V2])
c2 = 0.5*cl(gd.predict(pd_f[V2])) + 0.5*cl(gs.predict(ps_f[V2]))
Tb = float(np.exp(minimize_scalar(lambda lt: nll(sg(lg(c2)/np.exp(lt)), y_f[V2]),
                                  bounds=(-1.5,1.5), method="bounded").x))

cands = {
    "raw": p_t,
    "temp": sg(lg(p_t)/T),
    "fused_iso": cl(gi.predict(p_t)),
    "BIC_T": sg(lg(0.5*cl(gd.predict(pd_t)) + 0.5*cl(gs.predict(ps_t)))/Tb),
    "oracle_bid": pi,
}
res = {}
print("数据集 %s | 测试 %d | M=%.5f | 真值均值 %.5f" % (a.expid, len(y_t), M, pi.mean()))
print("%-12s %-11s %-11s %-13s %-13s" % ("方法", "ECE", "期望利润", "实现利润", "后悔(相对最优)"))
best = None
for k, q in cands.items():
    e = ece(q, y_t, a.bins)
    ep, rp = profit(q, pi, y_t, M)
    res[k] = {"ece": e, "exp_profit": ep, "real_profit": rp}
for k in cands:
    key = "oracle_bid"
    regret = res[key]["exp_profit"] - res[k]["exp_profit"]
    print("%-12s %-11.6f %-11.6f %-13.6f %-13.6f" % (
        k, res[k]["ece"], res[k]["exp_profit"], res[k]["real_profit"], regret))
os.makedirs("results", exist_ok=True)
json.dump({"expid": a.expid, "M": M, "res": res}, open(f"results/decision_{a.expid}.json","w"), indent=2)
