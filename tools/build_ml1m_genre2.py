"""把 MovieLens-1M 构造成 CTR 格式并转成 FuxiCTR h5。

CTR 形式（常用）：每条 (user, movie) 评分视为一次曝光，
label = 1 if rating >= 4 else 0。
特征：user_id / movie_id / gender / age / occupation / genre(多热) / year
"""
import argparse, gc, json, os, sys, time
import numpy as np
if not hasattr(np, "Inf"): np.Inf = np.inf

ap = argparse.ArgumentParser()
ap.add_argument("--raw", default="/tmp/ml-1m/ml-1m")
ap.add_argument("--csv-dir", default="/tmp/ml1m_csv")
ap.add_argument("--out", default="data/ml1m_h5")
ap.add_argument("--seed", type=int, default=2025)
a = ap.parse_args()

os.makedirs(a.csv_dir, exist_ok=True)
users = {}
for line in open(os.path.join(a.raw, "users.dat"), encoding="latin-1"):
    uid, g, age, occ, _zip = line.rstrip("\n").split("::")
    users[uid] = (g, age, occ)

movies = {}
for line in open(os.path.join(a.raw, "movies.dat"), encoding="latin-1"):
    mid, title, genres = line.rstrip("\n").split("::")
    year = title.strip()[-5:-1] if title.strip().endswith(")") else "0"
    movies[mid] = (genres.split("|"), year)

rows = []
for line in open(os.path.join(a.raw, "ratings.dat"), encoding="latin-1"):
    uid, mid, rating, _ts = line.rstrip("\n").split("::")
    if uid not in users or mid not in movies: continue
    g, age, occ = users[uid]; genres, year = movies[mid]
    rows.append((uid, mid, g, age, occ, "^".join(genres), year, 1 if int(rating) >= 4 else 0))
print("样本数:", len(rows))

rng = np.random.default_rng(a.seed); idx = rng.permutation(len(rows))
n = len(rows); n_tr, n_va = int(n*0.8), int(n*0.1)
splits = {"train": idx[:n_tr], "valid": idx[n_tr:n_tr+n_va], "test": idx[n_tr+n_va:]}
hdr = "user_id,movie_id,gender,age,occupation,genre,year,label\n"
for name, ids in splits.items():
    with open(os.path.join(a.csv_dir, name + ".csv"), "w") as f:
        f.write(hdr)
        for i in ids:
            r = rows[i]
            f.write("%s,%s,%s,%s,%s,%s,%s,%d\n" % r)
    print("  %-6s %d 条" % (name, len(ids)))

pos = sum(r[7] for r in rows)
print("正例率: %.2f%%" % (pos/len(rows)*100))

spec = dict(
    label_col={"dtype": "float", "name": "label"},
    min_categr_count=2,
    feature_cols=[
        {"active": True, "dtype": "str", "type": "categorical",
         "name": ["user_id", "movie_id", "gender", "age", "occupation", "year"]},
        {"active": True, "dtype": "str", "type": "sequence", "encoder": "MaskedSumPooling",
         "max_len": 6, "splitter": "^", "name": "genre"},
    ],
    processor="fuxictr.preprocess")
p = dict(data_format="csv", data_root=os.path.dirname(a.csv_dir.rstrip("/")) + "/",
         dataset_id="ml1m_genre2", train_data=os.path.join(a.csv_dir, "train.csv"),
         valid_data=os.path.join(a.csv_dir, "valid.csv"),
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
fm = FeatureMap("ml1m_genre2", a.out); fm.load(fmj, {"embedding_dim": 16})
got = {k: v["vocab_size"] for k, v in fm.features.items()}
print("vocab_sum =", sum(got.values()), "| n_fields =", fm.num_fields)
json.dump({"vocab_all": got, "n_fields": int(fm.num_fields)}, open(os.path.join(a.out,"build_summary.json"),"w"), indent=2)
for f in sorted(os.listdir(a.out)):
    fp = os.path.join(a.out, f)
    if os.path.isfile(fp): print("  %-24s %8.1f MB" % (f, os.path.getsize(fp)/1e6))
