"""BIC-T 的两项关键验证：
  A. 配对自举检验：BIC-T vs 融合等渗的差距是否稳定（同一份留出集重采样 10 次）
  B. 效率实测：结点数、存储字节、推理延迟
"""
import argparse, json, os, sys, time
import numpy as np, torch
from scipy.optimize import minimize_scalar
from scipy.stats import wilcoxon
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
from fuxictr.utils import load_config
from fuxictr.features import FeatureMap
from fuxictr.pytorch.dataloaders import H5DataLoader

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True); ap.add_argument("--expid", required=True)
ap.add_argument("--repo", required=True); ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--repeats", type=int, default=10); ap.add_argument("--bins", type=int, default=20)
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

pd_f, ps_f, p_f, y_f = collect("valid")
pd_t, ps_t, p_t, y_t = collect("test")
n = len(y_f)

rows = []
t0 = time.time()
for r in range(a.repeats):
    rng = np.random.default_rng(500 + r)
    idx = rng.integers(0, n, size=n)          # 有放回自举
    gd = IsotonicRegression(out_of_bounds="clip", y_min=1e-7, y_max=1-1e-7).fit(pd_f[idx], y_f[idx])
    gs = IsotonicRegression(out_of_bounds="clip", y_min=1e-7, y_max=1-1e-7).fit(ps_f[idx], y_f[idx])
    iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-7, y_max=1-1e-7).fit(p_f[idx], y_f[idx])
    cf = 0.5*np.clip(gd.predict(pd_f[idx]),1e-7,1-1e-7) + 0.5*np.clip(gs.predict(ps_f[idx]),1e-7,1-1e-7)
    T = float(np.exp(minimize_scalar(lambda lt: nll(sg(lg(cf)/np.exp(lt)), y_f[idx]),
                                     bounds=(-1.5,1.5), method="bounded").x))
    ct = 0.5*np.clip(gd.predict(pd_t),1e-7,1-1e-7) + 0.5*np.clip(gs.predict(ps_t),1e-7,1-1e-7)
    q_bic = sg(lg(ct)/T)
    q_iso = np.clip(iso.predict(p_t), 1e-7, 1-1e-7)
    rows.append({"bic": ece(q_bic, y_t, a.bins), "iso": ece(q_iso, y_t, a.bins),
                 "auc_bic": float(roc_auc_score(y_t, q_bic)), "auc_iso": float(roc_auc_score(y_t, q_iso))})
print("配对自举 %d 轮（耗时 %.0fs）" % (a.repeats, time.time()-t0))
bic = np.array([r["bic"] for r in rows]); iso = np.array([r["iso"] for r in rows])
diff = iso - bic
print("  BIC-T : %.5f ± %.5f" % (bic.mean(), bic.std()))
print("  融合等渗: %.5f ± %.5f" % (iso.mean(), iso.std()))
print("  差值(等渗−BIC-T): %.5f ± %.5f  全部为正: %s" % (diff.mean(), diff.std(), bool((diff > 0).all())))
try:
    st = wilcoxon(iso, bic)
    print("  Wilcoxon 符号秩检验 p = %.4f" % st.pvalue)
except Exception as e:
    print("  检验失败:", e)
auc_b = np.array([r["auc_bic"] for r in rows]); auc_i = np.array([r["auc_iso"] for r in rows])
print("  AUC: BIC-T %.6f ± %.6f | 等渗 %.6f ± %.6f" % (auc_b.mean(), auc_b.std(), auc_i.mean(), auc_i.std()))

# B. 效率实测
gd = IsotonicRegression(out_of_bounds="clip", y_min=1e-7, y_max=1-1e-7).fit(pd_f, y_f)
gs = IsotonicRegression(out_of_bounds="clip", y_min=1e-7, y_max=1-1e-7).fit(ps_f, y_f)
K = len(gd.X_thresholds_) + len(gs.X_thresholds_)
npx = (gd.X_thresholds_.nbytes + gd.y_thresholds_.nbytes + gs.X_thresholds_.nbytes + gs.y_thresholds_.nbytes)
print("\n效率：结点总数 K=%d（d=%d, s=%d）| 权重字节 %.1f KB" % (K, len(gd.X_thresholds_), len(gs.X_thresholds_), npx/1024))
xs = pd_t[:200000]
t1 = time.time(); _ = gd.predict(xs); t2 = time.time(); _ = gs.predict(xs); t3 = time.time()
print("  推理：20 万条耗时 %.3fs（%.2f μs/条，两支合计）" % ((t3-t1), (t3-t1)/len(xs)*1e6))
json.dump({"expid": a.expid, "rows": rows, "K": int(K), "bytes": int(npx)}, open(f"results/bictval_{a.expid}.json","w"), indent=2)
