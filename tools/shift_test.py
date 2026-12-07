"""分布偏移下校准器的鲁棒性（受控实验）。

把 valid 按某字段取值切成 A、B 两组：
  匹配：用 B 拟合，在 test-B 上评估
  错配：用 A 拟合，在 test-B 上评估
两者之差即"拟合集分布不匹配"的代价。同时比较温度缩放 / 融合等渗 / BIC-T。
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
ap.add_argument("--field", default="source_system_tab")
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
col = fm.get_column_index(a.field)

def collect(stage):
    if stage == "valid": _, gen = H5DataLoader(fm, stage="train", **params).make_iterator()
    else: gen = H5DataLoader(fm, stage="test", **params).make_iterator()
    PD, PS, P, Y, G = [], [], [], [], []
    with torch.no_grad():
        for b in gen:
            o = model.forward(b)
            PD.append(o["y_d"].cpu().numpy().ravel()); PS.append(o["y_s"].cpu().numpy().ravel())
            P.append(o["y_pred"].cpu().numpy().ravel()); Y.append(model.get_labels(b).cpu().numpy().ravel())
            G.append(b[:, col].cpu().numpy().astype("int64"))
    c = lambda L: np.concatenate(L).astype(np.float64 if L is PD else "int64")
    return (np.concatenate(PD).astype(np.float64), np.concatenate(PS).astype(np.float64),
            np.concatenate(P).astype(np.float64), np.concatenate(Y).astype(np.float64), np.concatenate(G))

pd_f, ps_f, p_f, y_f, g_f = collect("valid")
pd_t, ps_t, p_t, y_t, g_t = collect("test")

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

vals, counts = np.unique(g_f, return_counts=True)
v_main = vals[np.argmax(counts)]          # 最大的一类作为 A
A = g_f == v_main; B = ~A
print("字段 %s：A 组(value=%d) n=%d，B 组 n=%d" % (a.field, v_main, A.sum(), B.sum()))

def fit_all(mask_f):
    d_, s_, p_, y_ = pd_f[mask_f], ps_f[mask_f], p_f[mask_f], y_f[mask_f]
    out = {}
    T = float(np.exp(minimize_scalar(lambda lt: nll(sg(lg(p_)/np.exp(lt)), y_),
                                     bounds=(-1.5,1.5), method="bounded").x))
    out["temp"] = T
    out["iso"] = IsotonicRegression(out_of_bounds="clip", y_min=1e-7, y_max=1-1e-7).fit(p_, y_)
    gd = IsotonicRegression(out_of_bounds="clip", y_min=1e-7, y_max=1-1e-7).fit(d_, y_)
    gs = IsotonicRegression(out_of_bounds="clip", y_min=1e-7, y_max=1-1e-7).fit(s_, y_)
    cf = 0.5*np.clip(gd.predict(d_),1e-7,1-1e-7) + 0.5*np.clip(gs.predict(s_),1e-7,1-1e-7)
    Tb = float(np.exp(minimize_scalar(lambda lt: nll(sg(lg(cf)/np.exp(lt)), y_),
                                      bounds=(-1.5,1.5), method="bounded").x))
    out["bic"] = (gd, gs, Tb); return out

def apply(cal, mask_t):
    d_, s_, p_, y_ = pd_t[mask_t], ps_t[mask_t], p_t[mask_t], y_t[mask_t]
    gd, gs, Tb = cal["bic"]
    q_bic = sg(lg(0.5*np.clip(gd.predict(d_),1e-7,1-1e-7) + 0.5*np.clip(gs.predict(s_),1e-7,1-1e-7))/Tb)
    q_iso = np.clip(cal["iso"].predict(p_), 1e-7, 1-1e-7)
    q_tmp = sg(lg(p_)/cal["temp"])
    return {"temp": ece(q_tmp,y_,a.bins), "iso": ece(q_iso,y_,a.bins), "bic": ece(q_bic,y_,a.bins),
            "auc_bic": float(roc_auc_score(y_, q_bic))}

cal_A = fit_all(A); cal_B = fit_all(B); cal_all = fit_all(np.ones(len(y_f), bool))
tB = B
res = {"matched": apply(cal_B, tB), "mismatched": apply(cal_A, tB),
       "fit_all": apply(cal_all, tB), "raw": {"ece": ece(p_t[tB], y_t[tB], a.bins)}}
print("  %-12s %-10s %-10s %-10s" % ("拟合集", "温度缩放", "融合等渗", "BIC-T"))
for k, label in (("matched","只用B"),("mismatched","只用A"),("fit_all","A+B全量")):
    r = res[k]
    print("  %-12s %-10.5f %-10.5f %-10.5f" % (label, r["temp"], r["iso"], r["bic"]))
print("  原始(未校准) ECE = %.5f" % res["raw"]["ece"])
print("  --- 错配代价（只用A − 只用B）---")
for m in ("temp","iso","bic"):
    print("  %-8s %+.5f (%+.1f%%)" % (m, res["mismatched"][m]-res["matched"][m],
          (res["mismatched"][m]-res["matched"][m])/max(res["matched"][m],1e-12)*100))
os.makedirs("results", exist_ok=True)
json.dump({"field": a.field, "v_main": int(v_main), "res": res}, open(f"results/shift_{a.expid}.json","w"), indent=2)
