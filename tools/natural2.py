"""自然跨段尺度失配检测（重写版）。"""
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
ap.add_argument("--min-seg", type=int, default=5000)
ap.add_argument("--controls", type=int, default=2)
ap.add_argument("--max-seg", type=int, default=30)
ap.add_argument("--max-test", type=int, default=300000)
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
    _, gen = H5DataLoader(fm, stage="train", **params).make_iterator() if stage == "valid" \
        else (None, H5DataLoader(fm, stage="test", **params).make_iterator())
    P, Y, X = [], [], []
    with torch.no_grad():
        for b in gen:
            o = model.forward(b)
            P.append(np.asarray(o["y_pred"].cpu().numpy()).reshape(-1))
            Y.append(np.asarray(model.get_labels(b).cpu().numpy()).reshape(-1))
            arr = b.cpu().numpy() if torch.is_tensor(b) else np.asarray(b)
            arr = np.asarray(arr)
            if arr.ndim == 1: arr = arr.reshape(1, -1)
            X.append(arr.astype(np.int64))
    return (np.concatenate(P).astype(np.float64), np.concatenate(Y).astype(np.float64),
            np.concatenate(X, axis=0))

iso = lambda p_, y_: IsotonicRegression(out_of_bounds="clip", y_min=1e-7, y_max=1-1e-7).fit(p_, y_)
cl = lambda v: np.clip(v, 1e-7, 1-1e-7)

p_v, y_v, X_v = collect("valid")
p_t, y_t, X_t = collect("test")
if a.max_test and len(y_t) > a.max_test:
    idx = np.random.default_rng(0).choice(len(y_t), a.max_test, replace=False)
    p_t, y_t, X_t = p_t[idx], y_t[idx], X_t[idx]
print("valid %d | test %d | X shape %s" % (len(y_v), len(y_t), X_t.shape), flush=True)

g = iso(p_v, y_v); q_glob = cl(g.predict(p_t))
auc_glob = float(roc_auc_score(y_t, q_glob))
print("全局等渗 AUC = %.6f" % auc_glob, flush=True)

def compact(seg_t):
    vals, counts = np.unique(seg_t, return_counts=True)
    if len(vals) <= a.max_seg: return None
    order = np.argsort(-counts)
    return set(vals[order[:a.max_seg]].tolist())

def calibrate(seg_v, seg_t):
    keep = compact(seg_t)
    if keep is not None:
        seg_v = np.where(np.isin(seg_v, list(keep)), seg_v, -1)
        seg_t = np.where(np.isin(seg_t, list(keep)), seg_t, -1)
    q = q_glob.copy()
    for s in np.unique(seg_t):
        mv = (seg_v == s); mt = (seg_t == s)
        if int(mv.sum()) >= a.min_seg and int(mt.sum()) >= 200:
            gi = iso(p_v[mv], y_v[mv])
            q[mt] = cl(gi.predict(p_t[mt]))
    return q

rows = []
for f in list(fm.features.keys()):
    col = fm.get_column_index(f)
    if isinstance(col, (list, tuple, np.ndarray)): col = int(np.asarray(col).ravel()[0])
    sv = np.asarray(X_v[:, col]).reshape(-1); st = np.asarray(X_t[:, col]).reshape(-1)
    q = calibrate(sv, st)
    auc = float(roc_auc_score(y_t, q))
    rng = np.random.default_rng(1); ctrl = []
    vals, counts = np.unique(st, return_counts=True)
    for _ in range(a.controls):
        perm = rng.permutation(len(st))
        fake = np.empty(len(st), dtype=np.int64); pos = 0
        for v_, c_ in zip(vals, counts):
            fake[perm[pos:pos+c_]] = v_; pos += c_
        fake_v = rng.choice(vals, size=len(sv))
        ctrl.append(float(roc_auc_score(y_t, calibrate(fake_v, fake))))
    c = float(np.mean(ctrl)) if ctrl else auc
    rows.append({"feature": f, "n_seg": int(len(vals)), "auc": auc,
                 "d_auc": auc - auc_glob, "ctrl_d_auc": c - auc_glob})
    print("  %-20s 段=%d ΔAUC=%+.6f 对照=%+.6f" % (f, len(vals), auc-auc_glob, c-auc_glob), flush=True)

rows.sort(key=lambda r: -r["d_auc"])
print("\n%-22s %-7s %-11s %-11s" % ("特征", "段数", "ΔAUC", "随机对照ΔAUC"))
for r in rows:
    flag = " ← 可能真实失配" if r["d_auc"] > r["ctrl_d_auc"] + 0.002 else ""
    print("%-22s %-7d %+.6f   %+.6f%s" % (r["feature"], r["n_seg"], r["d_auc"], r["ctrl_d_auc"], flag))
os.makedirs("results", exist_ok=True)
json.dump({"expid": a.expid, "auc_global": auc_glob, "rows": rows},
          open(f"results/natural2_{a.expid}.json","w"), indent=2)
