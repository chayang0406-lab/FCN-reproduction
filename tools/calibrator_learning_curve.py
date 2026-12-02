"""校准器统一谱系 + 样本效率曲线。

统一形式  p = sigmoid(a*z_d + c*z_s + b)
  无校准      : a=c=0.5, b=0
  温度缩放    : a=c=1/(2T), b=0
  分支校准    : a=1/(2T_d), c=1/(2T_s), b=0
  三参数      : a, c, b 全自由（等价于对 [z_d,z_s] 做无正则逻辑回归）
  等渗回归    : 对融合概率做分段单调映射
  分支等渗    : 两支各自等渗后平均

对每个拟合集规模 n，重复拟合并在测试集上评估，得到样本效率曲线。
"""
import argparse, json, os, sys
import numpy as np, torch
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from fuxictr.utils import load_config
from fuxictr.features import FeatureMap
from fuxictr.pytorch.dataloaders import H5DataLoader

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True); ap.add_argument("--expid", required=True)
ap.add_argument("--repo", required=True); ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--fit-stage", default="valid")
ap.add_argument("--sizes", default="1000,5000,20000,100000,300000,700000")
ap.add_argument("--repeats", type=int, default=3)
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

def collect(stage):
    if stage == "valid": _, gen = H5DataLoader(fm, stage="train", **params).make_iterator()
    elif stage == "train": gen, _ = H5DataLoader(fm, stage="train", **params).make_iterator()
    else: gen = H5DataLoader(fm, stage="test", **params).make_iterator()
    PD, PS, P, Y = [], [], [], []
    with torch.no_grad():
        for b in gen:
            o = model.forward(b)
            PD.append(o["y_d"].detach().cpu().numpy().ravel()); PS.append(o["y_s"].detach().cpu().numpy().ravel())
            P.append(o["y_pred"].detach().cpu().numpy().ravel()); Y.append(model.get_labels(b).detach().cpu().numpy().ravel())
    cat = lambda L: np.concatenate(L).astype(np.float64)
    return cat(PD), cat(PS), cat(P), cat(Y)

def lg(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1 - 1e-12); return np.log(p / (1 - p))
def ece(prob, y, nb):
    o = np.argsort(prob, kind="stable"); e = 0.0
    for idx in np.array_split(o, nb):
        if len(idx) == 0: continue
        e += len(idx) / len(prob) * abs(float(y[idx].mean()) - float(prob[idx].mean()))
    return float(e)
def nll(q, y):
    q = np.asarray(q, dtype=np.float64)
    return -np.mean(y * np.log(np.clip(q, 1e-12, 1.0)) + (1 - y) * np.log(np.clip(1 - q, 1e-12, 1.0)))
sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))

pd_f, ps_f, p_f, y_f = collect(a.fit_stage)
pd_t, ps_t, p_t, y_t = collect("test")
zd_f, zs_f, zf = lg(pd_f), lg(ps_f), lg(p_f)
zd_t, zs_t, zt = lg(pd_t), lg(ps_t), lg(p_t)

def fit_ts(z, y):
    r = minimize(lambda v: nll(sig(z / np.exp(v[0])), y), [0.0], method="Nelder-Mead",
                 options={"xatol": 1e-4, "fatol": 1e-10, "maxiter": 400})
    return float(np.exp(r.x[0]))
def fit_branch_ts(zd, zs, y):
    r = minimize(lambda v: nll(sig(0.5*zd/np.exp(v[0]) + 0.5*zs/np.exp(v[1])), y), [0.0, 0.0],
                 method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-10, "maxiter": 1500})
    return float(np.exp(r.x[0])), float(np.exp(r.x[1]))

def eval_all(n_fit, seed):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(y_f), size=min(n_fit, len(y_f)), replace=False)
    Zd, Zs, Z, yf_ = zd_f[idx], zs_f[idx], zf[idx], y_f[idx]
    out = {}
    # 0 参数
    out["none"] = sig(zt)
    # 1 参数：温度缩放
    T = fit_ts(Z, yf_); out["temp(1p)"] = sig(zt / T)
    # 2 参数：分支校准
    Td, Ts = fit_branch_ts(Zd, Zs, yf_); out["branch(2p)"] = sig(0.5*zd_t/Td + 0.5*zs_t/Ts)
    # 3 参数：逻辑回归（含偏置）
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000).fit(np.c_[Zd, Zs], yf_)
    out["linear(3p)"] = lr.predict_proba(np.c_[zd_t, zs_t])[:, 1]
    # 非参数：等渗（融合概率）
    iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-7, y_max=1-1e-7).fit(p_f[idx], yf_)
    out["isotonic"] = np.clip(iso.predict(p_t), 1e-7, 1-1e-7)
    # 分支等渗
    i1 = IsotonicRegression(out_of_bounds="clip", y_min=1e-7, y_max=1-1e-7).fit(pd_f[idx], yf_)
    i2 = IsotonicRegression(out_of_bounds="clip", y_min=1e-7, y_max=1-1e-7).fit(ps_f[idx], yf_)
    out["branchIso"] = 0.5*np.clip(i1.predict(pd_t), 1e-7, 1-1e-7) + 0.5*np.clip(i2.predict(ps_t), 1e-7, 1-1e-7)
    return out

sizes = [int(x) for x in a.sizes.split(",")]
methods = ["none", "temp(1p)", "branch(2p)", "linear(3p)", "isotonic", "branchIso"]
curve = {m: {} for m in methods}
for n in sizes:
    acc = {m: [] for m in methods}
    for r in range(a.repeats):
        res = eval_all(n, seed=1000 + r)
        for m, q in res.items():
            acc[m].append(ece(q, y_t, a.bins))
    for m in methods:
        curve[m][n] = {"ece_mean": float(np.mean(acc[m])), "ece_std": float(np.std(acc[m]))}

# 完整拟合集的结果（含 AUC）
full = eval_all(len(y_f), seed=7)
full_metrics = {m: {"ece": ece(q, y_t, a.bins), "auc": float(roc_auc_score(y_t, q)),
                    "brier": float(np.mean((q - y_t) ** 2))} for m, q in full.items()}
os.makedirs("results", exist_ok=True)
json.dump({"expid": a.expid, "sizes": sizes, "curve": curve, "full": full_metrics},
          open(f"results/calcurve_{a.expid}.json", "w"), indent=2)

print("SUMMARY %s | 拟合集=%d 测试集=%d" % (a.expid, len(y_f), len(y_t)))
print("  %-12s" % "n" + "".join("%-12s" % m for m in methods))
for n in sizes:
    print("  %-12d" % n + "".join("%-12.5f" % curve[m][n]["ece_mean"] for m in methods))
print("  --- 完整拟合集 ---")
for m in methods:
    v = full_metrics[m]
    print("  %-12s ECE=%.6f AUC=%.6f Brier=%.6f" % (m, v["ece"], v["auc"], v["brier"]))
