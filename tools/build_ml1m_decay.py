"""ML-1M 时间衰减重采样：训练集按"越新权重越大"重采样，测试集固定为最后 10%。

用于检验时间衰减加权能否缓解兴趣漂移（对比 ml1m_time 的等权训练）。
总训练条数保持一致，只改变"新旧样本的配比"。
"""
import argparse, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--raw", default="/tmp/ml1m2/ml-1m")
ap.add_argument("--csv-dir", default="/tmp/ml1m_decay_csv")
ap.add_argument("--out", default="/tmp")
ap.add_argument("--decay", type=float, default=1.0, help="衰减系数 lambda；样本权重 exp(lambda*age)")
ap.add_argument("--train-end", type=float, default=0.8)
ap.add_argument("--dataset-id", default="ml1m_decay")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
os.makedirs(a.csv_dir, exist_ok=True)

users = {}
for line in open(os.path.join(a.raw, "users.dat"), encoding="latin-1"):
    uid, g, age, occ, _z = line.rstrip("\n").split("::"); users[uid] = (g, age, occ)
movies = {}
for line in open(os.path.join(a.raw, "movies.dat"), encoding="latin-1"):
    mid, title, genres = line.rstrip("\n").split("::")
    year = title.strip()[-5:-1] if title.strip().endswith(")") else "0"
    movies[mid] = (genres.split("|"), year)
rows = []
for line in open(os.path.join(a.raw, "ratings.dat"), encoding="latin-1"):
    uid, mid, rating, ts = line.rstrip("\n").split("::")
    if uid not in users or mid not in movies: continue
    g, age, occ = users[uid]; genres, year = movies[mid]
    rows.append((int(ts), uid, mid, g, age, occ, "^".join(genres), year, 1 if int(rating) >= 4 else 0))
rows.sort(key=lambda r: r[0])
n = len(rows)
i1, i2 = int(n * 0.9), n
j0, j1 = 0, int(n * a.train_end)

# 训练段内按时间线性归一化到 [0,1]
m = j1 - j0
age = np.arange(m, dtype=np.float64) / max(m - 1, 1)
if a.decay <= 0:
    train = rows[j0:j1]
    print("decay=0（不重采样，等权）")
else:
    w = np.exp(a.decay * age)
    p = w / w.sum()
    rng = np.random.default_rng(a.seed)
    idx = rng.choice(m, size=m, replace=True, p=p)
    train = [rows[j0 + k] for k in idx]
valid = rows[int(n * 0.8):i1]; test = rows[i1:i2]

print("decay=%.1f | 训练 %d 条 | 测试 %d 条" % (a.decay, len(train), len(test)))
if a.decay > 0:
    print("被采到的不同样本占比 %.2f%%" % (len(set(idx)) / m * 100))

hdr = "user_id,movie_id,gender,age,occupation,genre,year,label\n"
for name, part in (("train", train), ("valid", valid), ("test", test)):
    with open(os.path.join(a.csv_dir, name + ".csv"), "w") as f:
        f.write(hdr)
        for r in part:
            f.write("%s,%s,%s,%s,%s,%s,%s,%d\n" % (r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8]))

spec = dict(label_col={"dtype": "float", "name": "label"}, min_categr_count=2,
    feature_cols=[
        {"active": True, "dtype": "str", "type": "categorical",
         "name": ["user_id", "movie_id", "gender", "age", "occupation", "year"]},
        {"active": True, "dtype": "str", "type": "sequence", "encoder": "MaskedSumPooling",
         "max_len": 6, "splitter": "^", "name": "genre"}])
p = dict(data_format="csv", data_root=os.path.dirname(a.csv_dir.rstrip("/")) + "/",
         dataset_id=a.dataset_id,
         train_data=os.path.join(a.csv_dir, "train.csv"), valid_data=os.path.join(a.csv_dir, "valid.csv"),
         test_data=os.path.join(a.csv_dir, "test.csv"),
         label_col=spec["label_col"], min_categr_count=spec["min_categr_count"],
         feature_cols=spec["feature_cols"], data_block_size=0, verbose=0)
from fuxictr.preprocess import FeatureProcessor, build_dataset
from fuxictr.features import FeatureMap
os.makedirs(a.out, exist_ok=True)
fmj = os.path.join(a.out, "feature_map.json")
if os.path.exists(fmj): os.remove(fmj)
fe = FeatureProcessor(**p)
p["train_data"], p["valid_data"], p["test_data"] = build_dataset(fe, **p)
fm = FeatureMap(a.dataset_id, a.out); fm.load(fmj, {"embedding_dim": 16})
print("vocab_sum =", sum(v["vocab_size"] for v in fm.features.values()))
