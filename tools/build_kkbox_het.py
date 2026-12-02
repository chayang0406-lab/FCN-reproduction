"""KKBox 异质负采样：city=1 段 w=0.10，其余段 w=0.02。

直接在已有的 h5 上做行过滤，避免重新解析 5.9M 行 CSV。
"""
import argparse, os, shutil
import numpy as np, h5py

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="data/kkbox_x1_h5")
ap.add_argument("--dst", default="data/kkbox_het_h5")
ap.add_argument("--w1", type=float, default=0.10)
ap.add_argument("--w2", type=float, default=0.02)
ap.add_argument("--city-a", type=int, default=1)
a = ap.parse_args()
os.makedirs(a.dst, exist_ok=True)

f = h5py.File(os.path.join(a.src, "train.h5"), "r")
keys = list(f.keys())
data = {k: f[k][:] for k in keys}
f.close()
city, label = data["city"], data["label"]
segA = city == a.city_a
pos = label > 0.5
rng = np.random.default_rng(2025)

keep = np.zeros(len(label), dtype=bool)
keep |= pos
for seg, w in ((segA, a.w1), (~segA, a.w2)):
    neg_idx = np.where(seg & ~pos)[0]
    sel = rng.choice(neg_idx, size=int(len(neg_idx)*w), replace=False)
    keep[sel] = True
idx = np.where(keep)[0]
print("原始 %d → 保留 %d（正 %d / 负 A %d / 负 B %d）" % (
    len(label), len(idx), int((pos & keep).sum()),
    int((segA & ~pos & keep).sum()), int((~segA & ~pos & keep).sum())))
print("基准率：%.4f → %.4f" % (label.mean(), label[idx].mean()))

with h5py.File(os.path.join(a.dst, "train.h5"), "w") as out:
    for k in keys:
        out.create_dataset(k, data=data[k][idx], dtype=data[k].dtype)
for name in ("valid.h5", "test.h5"):
    shutil.copy(os.path.join(a.src, name), os.path.join(a.dst, name))
for name in ("feature_map.json", "feature_vocab.json", "feature_processor.pkl"):
    p = os.path.join(a.src, name)
    if os.path.exists(p): shutil.copy(p, os.path.join(a.dst, name))
print("已写入", a.dst)
