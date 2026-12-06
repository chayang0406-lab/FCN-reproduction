"""把低频/未见取值映射到哈希桶，用于缓解冷启动。

规则：
  在训练集出现次数 >= min-count 的值保持不变；
  其余值（含测试集中的新值）映射为 RARE_<hash(value) % num_buckets>。
这样新广告位不再是单一的 OOV 向量，而是落到 K 个"学过的"共享桶之一。
"""
import argparse, os, hashlib
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True, help="含 train.csv/test.csv 的目录")
ap.add_argument("--dst", required=True)
ap.add_argument("--min-count", type=int, default=5)
ap.add_argument("--buckets", type=int, default=256)
ap.add_argument("--fields", default="all")
a = ap.parse_args()
os.makedirs(a.dst, exist_ok=True)

tr = pd.read_csv(os.path.join(a.src, "train.csv"), dtype=str)
te = pd.read_csv(os.path.join(a.src, "test.csv"), dtype=str)
label = "label"
feats = [c for c in tr.columns if c != label]
if a.fields != "all":
    feats = [f for f in a.fields.split(",") if f in tr.columns]

def bucket(v):
    return "RARE_%d" % (int(hashlib.md5(str(v).encode()).hexdigest()[:8], 16) % a.buckets)

for f in feats:
    vc = tr[f].value_counts()
    keep = set(vc[vc >= a.min_count].index)
    map_tr = {v: v for v in keep}
    tr[f] = tr[f].map(lambda v: v if v in map_tr else bucket(v))
    te[f] = te[f].map(lambda v: v if v in keep else bucket(v))
    n_rare = int((~tr[f].isin(keep)).sum())
    print("%-14s 保留 %6d 个值 | 训练中映射到桶 %8d 条 (%.2f%%)" % (f, len(keep), n_rare, n_rare / len(tr) * 100))

tr.to_csv(os.path.join(a.dst, "train.csv"), index=False)
te.to_csv(os.path.join(a.dst, "test.csv"), index=False)
print("已写出:", a.dst)
