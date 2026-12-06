"""在保留全部样本的前提下，额外重复一部分样本，用于检验"近期加权"本身是否有效。

两组等大小对照：
  均匀组：80 万全量 + 20 万随机重复（基线）
  近期组：80 万全量 + 20 万「最近 25%」的重复
两者不同样本数相同（80 万），只有"额外重复来自哪里"不同。
"""
import argparse, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--raw", default="/tmp/ml1m2/ml-1m")
ap.add_argument("--csv-dir", default="/tmp/ml1m_dup_csv")
ap.add_argument("--out", default="/tmp")
ap.add_argument("--extra", type=int, default=200000)
ap.add_argument("--recent-frac", type=float, default=0.0, help="额外重复从最近这部分抽取；0 表示均匀随机")
ap.add_argument("--dataset-id", default="ml1m_dup")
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
j1 = int(n * 0.8)
train = rows[:j1]
valid = rows[int(n * 0.8):int(n * 0.9)]
test = rows[int(n * 0.9):]

rng = np.random.default_rng(a.seed)
if a.recent_frac > 0:
    start = int(len(train) * (1 - a.recent_frac))
    pool = range(start, len(train))
    src = "最近 %.0f%%（%d 条中）" % (a.recent_frac * 100, len(train) - start)
else:
    pool = range(0, len(train))
    src = "全部训练段均匀"
idx = rng.choice(np.array(list(pool)), size=a.extra, replace=True)
dup = [train[i] for i in idx]
train_full = train + dup
print("%s | 额外重复 %d 条 | 总训练 %d 条 | 不同样本 %d | 测试 %d" % (
    src, a.extra, len(train_full), len(set(idx)) if a.recent_frac == 0 else len(set(idx)), len(test)))

hdr = "user_id,movie_id,gender,age,occupation,genre,year,label\n"
for name, part in (("train", train_full), ("valid", valid), ("test", test)):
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
