"""用"新鲜数据"重新校准：模拟部署后拿到的近期数据。

时间切分的测试集本身按时间有序。用它的前半段拟合校准器、后半段评估，
等价于"用最近一段数据校准，服务接下来的流量"。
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
ap.add_argument("--fit-frac", type=float, default=0.3, help="用测试集前多少比例做校准")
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
gen = H5DataLoader(fm, stage="test", **params).make_iterator()
P, Y = [], []
with torch.no_grad():
    for b in gen:
        o = model.forward(b)
        P.append(o["y_pred"].cpu().numpy().ravel()); Y.append(model.get_labels(b).cpu().numpy().ravel())
p = np.concatenate(P).astype(np.float64); y = np.concatenate(Y).astype(np.float64)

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

n = len(y); k = int(n*a.fit_frac)
A, B = slice(0, k), slice(k, n)
print("测试集 %d 条，用前 %d 条（%.0f%%）校准，评估后 %d 条" % (n, k, a.fit_frac*100, n-k))
print("  基准率：拟合段 %.4f | 评估段 %.4f" % (y[A].mean(), y[B].mean()))

T = float(np.exp(minimize_scalar(lambda lt: nll(sg(lg(p[A])/np.exp(lt)), y[A]),
                                 bounds=(-1.5,1.5), method="bounded").x))
g = iso(p[A], y[A])
print("%-10s %-11s %-11s" % ("方法", "评估段 ECE", "相对原始"))
base = ece(p[B], y[B], a.bins)
for name, q in (("原始", p[B]), ("温度缩放", sg(lg(p[B])/T)), ("等渗", cl(g.predict(p[B])))):
    e = ece(q, y[B], a.bins)
    print("%-10s %-11.6f %-11.1f%%" % (name, e, (e-base)/base*100))
os.makedirs("results", exist_ok=True)
json.dump({"expid": a.expid, "fit_frac": a.fit_frac, "n_eval": n-k,
           "base_fit": float(y[A].mean()), "base_eval": float(y[B].mean()),
           "raw": base, "temp": ece(sg(lg(p[B])/T), y[B], a.bins),
           "iso": ece(cl(g.predict(p[B])), y[B], a.bins)},
          open(f"results/fresh_{a.expid}.json","w"), indent=2)
