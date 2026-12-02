"""检验"ECE / 噪声下限"这个比值对分箱数是否稳健。"""
import argparse, json, os, sys
import numpy as np, torch
from fuxictr.utils import load_config
from fuxictr.features import FeatureMap
from fuxictr.pytorch.dataloaders import H5DataLoader

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True); ap.add_argument("--expid", required=True)
ap.add_argument("--repo", required=True); ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--bins", default="10,15,20,30,50")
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
base = float(y.mean()); N = len(y)
print("数据集 %s | n=%d | base=%.6f" % (a.expid, N, base))
print("%-6s %-12s %-12s %-12s %-10s" % ("箱数","ECE","SE_bin","期望ECE","比值"))
rows = []
for nb in [int(x) for x in a.bins.split(",")]:
    o = np.argsort(p, kind="stable"); e = 0.0; ses = []
    for idx in np.array_split(o, nb):
        if not len(idx): continue
        acc = float(y[idx].mean()); conf = float(p[idx].mean())
        e += len(idx)/N*abs(acc-conf)
        ses.append(np.sqrt(max(acc*(1-acc), 1e-18)/len(idx)))
    se = float(np.mean(ses))          # 按箱平均的标准误
    exp_ece = 0.8*se
    rows.append({"bins": nb, "ece": e, "se": se, "ratio": e/exp_ece if exp_ece > 0 else None})
    print("%-6d %-12.6f %-12.6f %-12.6f %-10.2f" % (nb, e, se, exp_ece, e/exp_ece if exp_ece else 0))
r = [x["ratio"] for x in rows if x["ratio"]]
print("比值范围 %.2f – %.2f（跨度 %.2f）" % (min(r), max(r), max(r)-min(r)))
os.makedirs("results", exist_ok=True)
json.dump({"expid": a.expid, "rows": rows}, open(f"results/noise_{a.expid}.json","w"), indent=2)
