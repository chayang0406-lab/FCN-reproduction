"""自然跨段尺度失配的检测。

对每个类别特征，比较"按该特征分段校准"与"全局校准"在测试集上的 AUC。
同时用随机分段（保持段大小）作为对照，估计分段拟合本身的噪声。

若某特征的 ΔAUC 显著高于随机对照，说明该特征上存在真实的跨段尺度失配。
"""
import argparse, json, os, sys
import numpy as np, torch
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
from fuxictr.utils import load_config
from fuxictr.features import FeatureMap
from fuxictr.pytorch.dataloaders import H5DataLoader

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True); ap.add_argument("--expid", required=True)
ap.add_argument("--repo", required=True); ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--min-seg", type=int, default=2000, help="段内最少样本数")
ap.add_argument("--controls", type=int, default=3, help="随机对照次数")
ap.add_argument("--max-test", type=int, default=0)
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
    P, Y, X = [], [], []
    with torch.no_grad():
        for b in gen:
            o = model.forward(b)
            P.append(o["y_pred"].cpu().numpy().ravel()); Y.append(model.get_labels(b).cpu().numpy().ravel())
            X.append(b.cpu().numpy().astype("int64"))
    c = lambda L: np.concatenate(L).astype(np.float64)
    return c(P), c(Y), np.concatenate(X)

iso = lambda p_, y_: IsotonicRegression(out_of_bounds="clip", y_min=1e-7, y_max=1-1e-7).fit(p_, y_)
cl = lambda v: np.clip(v, 1e-7, 1-1e-7)
p_v, y_v, X_v = collect("valid"); p_t, y_t, X_t = collect("test")
if a.max_test and len(y_t) > a.max_test:
    idx = np.random.default_rng(0).choice(len(y_t), a.max_test, replace=False)
    p_t, y_t, X_t = p_t[idx], y_t[idx], X_t[idx]
print("valid %d | test %d" % (len(y_v), len(y_t)))

g = iso(p_v, y_v); q_glob = cl(g.predict(p_t))
auc_glob = roc_auc_score(y_t, q_glob)
print("全局等渗 AUC = %.6f" % auc_glob)

def seg_calibrate(seg_v, seg_t):
    q = q_glob.copy()
    for s in np.unique(seg_t):
        mv, mt = seg_v == s, seg_t == s
        if mv.sum() >= a.min_seg and mt.sum() >= 200:
            gi = iso(p_v[mv], y_v[mv]); q[mt] = cl(gi.predict(p_t[mt]))
    return q

rows = []
for f in [k for k in fm.features if k not in ("label",)]:
    try: col = fm.get_column_index(f)
    except Exception: continue
    sv, st = X_v[:, col], X_t[:, col]
    q = seg_calibrate(sv, st)
    auc = roc_auc_score(y_t, q)
    # 随机对照：保持同样的段划分大小，但随机分配
    rng = np.random.default_rng(1); ctrl = []
    vals, counts = np.unique(st, return_counts=True)
    for _ in range(a.controls):
        perm = rng.permutation(len(st))
        fake_t = np.empty(len(st), dtype=np.int64); fake_v = np.empty(len(sv), dtype=np.int64)
        pos = 0
        for v_, c_ in zip(vals, counts):
            fake_t[perm[pos:pos+c_]] = v_; pos += c_
        fake_v = rng.choice(vals, size=len(sv))
        ctrl.append(roc_auc_score(y_t, seg_calibrate(fake_v, fake_t)))
    ctrl = float(np.mean(ctrl)) if ctrl else auc
    rows.append({"feature": f, "n_seg": int(len(vals)), "auc": float(auc),
                 "d_auc": float(auc - auc_glob), "ctrl_d_auc": float(ctrl - auc_glob)})
rows.sort(key=lambda r: -r["d_auc"])
print("\n%-22s %-7s %-11s %-11s %-11s" % ("特征", "段数", "分段校准AUC", "ΔAUC", "随机对照ΔAUC"))
for r in rows:
    flag = "  ← 可能真实失配" if r["d_auc"] > r["ctrl_d_auc"] + 0.002 else ""
    print("%-22s %-7d %-11.6f %+.6f %+.6f%s" % (
        r["feature"], r["n_seg"], r["auc"], r["d_auc"], r["ctrl_d_auc"], flag))
os.makedirs("results", exist_ok=True)
json.dump({"expid": a.expid, "auc_global": float(auc_glob), "rows": rows},
          open(f"results/natural_{a.expid}.json","w"), indent=2)
