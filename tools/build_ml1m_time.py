"""ML-1M 的时间切分版本：按评分时间戳排序，早期训练、晚期测试。

与随机切分（build_ml1m.py）形成对照，用于检验时序漂移的影响。
附加时间特征：rating 的年份与月份（从 timestamp 解析）。
"""
import argparse, os
import numpy as np, json, datetime

ap = argparse.ArgumentParser()
ap.add_argument("--raw", default="/tmp/ml1m_raw/ml-1m")
ap.add_argument("--csv-dir", default="/tmp/ml1m_time_csv")
ap.add_argument("--out", default="/tmp/ml1m_time_h5")
a = ap.parse_args()
os.makedirs(a.csv_dir, exist_ok=True)

users = {}
for line in open(os.path.join(a.raw, "users.dat"), encoding="latin-1"):
    uid, g, age, occ, _z = line.rstrip("\n").split("::")
    users[uid] = (g, age, occ)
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
    dt = datetime.datetime.utcfromtimestamp(int(ts))
    rows.append((int(ts), uid, mid, g, age, occ, "|".join(genres), year,
                 "%d-%02d" % (dt.year, dt.month), 1 if int(rating) >= 4 else 0))
rows.sort(key=lambda r: r[0])
print("样本数:", len(rows), "| 时间跨度:", datetime.datetime.utcfromtimestamp(rows[0][0]).date(),
      "→", datetime.datetime.utcfromtimestamp(rows[-1][0]).date())

n = len(rows); n_tr, n_va = int(n*0.8), int(n*0.1)
splits = {"train": rows[:n_tr], "valid": rows[n_tr:n_tr+n_va], "test": rows[n_tr+n_va:]}
hdr = "user_id,movie_id,gender,age,occupation,genre,year,month,label\n"
for name, part in splits.items():
    with open(os.path.join(a.csv_dir, name + ".csv"), "w") as f:
        f.write(hdr)
        for r in part:
            f.write("%s,%s,%s,%s,%s,%s,%s,%s,%d\n" % (r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9]))
    print("  %-6s %d 条 | %s" % (name, len(part), datetime.datetime.utcfromtimestamp(part[0][0]).date()))
print("正例率: train %.2f%% | test %.2f%%" % (
    np.mean([r[9] for r in splits["train"]])*100, np.mean([r[9] for r in splits["test"]])*100))

spec = dict(label_col={"dtype": "float", "name": "label"}, min_categr_count=2,
    feature_cols=[
        {"active": True, "dtype": "str", "type": "categorical",
         "name": ["user_id", "movie_id", "gender", "age", "occupation", "year", "month"]},
        {"active": True, "dtype": "str", "type": "sequence", "encoder": "MaskedSumPooling",
         "max_len": 3, "name": "genre"}])
p = dict(data_format="csv", data_root=os.path.dirname(a.csv_dir.rstrip("/")) + "/",
         dataset_id="ml1m_time",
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
fm = FeatureMap("ml1m_time", a.out); fm.load(fmj, {"embedding_dim": 16})
print("vocab_sum =", sum(v["vocab_size"] for v in fm.features.values()), "| fields =", fm.num_fields)
