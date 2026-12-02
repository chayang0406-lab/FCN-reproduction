"""ML-1M 时间切分变体：训练集只取"最近"的一段，用于检验
'数据更少但更新'是否优于'数据更多但更旧'。"""
import argparse, os, datetime
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--raw", default="/tmp/ml1m_raw/ml-1m")
ap.add_argument("--csv-dir", default="/tmp/ml1m_recent_csv")
ap.add_argument("--out", default="/tmp/ml1m_recent_h5")
ap.add_argument("--train-start", type=float, default=0.4, help="训练段起点（占总时间轴比例）")
ap.add_argument("--train-end", type=float, default=0.8)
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
    rows.append((int(ts), uid, mid, g, age, occ, "|".join(genres), year, 1 if int(rating) >= 4 else 0))
rows.sort(key=lambda r: r[0])
n = len(rows)
i0, i1, i2 = int(n*0.8), int(n*0.9), n          # valid: 0.8-0.9, test: 0.9-1.0
j0, j1 = int(n*a.train_start), int(n*a.train_end)  # 训练：可配置
train = rows[j0:j1]; valid = rows[i0:i1]; test = rows[i2 if False else i1:i2]
hdr = "user_id,movie_id,gender,age,occupation,genre,year,label\n"
for name, part in (("train", train), ("valid", valid), ("test", test)):
    with open(os.path.join(a.csv_dir, name + ".csv"), "w") as f:
        f.write(hdr)
        for r in part:
            f.write("%s,%s,%s,%s,%s,%s,%s,%d\n" % (r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8]))
    print("%-6s %6d 条 | %s → %s" % (name, len(part),
        datetime.datetime.utcfromtimestamp(part[0][0]).date(),
        datetime.datetime.utcfromtimestamp(part[-1][0]).date()))
print("正例率: train %.2f%% | test %.2f%%" % (
    np.mean([r[8] for r in train])*100, np.mean([r[8] for r in test])*100))

spec = dict(label_col={"dtype": "float", "name": "label"}, min_categr_count=2,
    feature_cols=[
        {"active": True, "dtype": "str", "type": "categorical",
         "name": ["user_id", "movie_id", "gender", "age", "occupation", "year"]},
        {"active": True, "dtype": "str", "type": "sequence", "encoder": "MaskedSumPooling",
         "max_len": 3, "name": "genre"}])
p = dict(data_format="csv", data_root=os.path.dirname(a.csv_dir.rstrip("/")) + "/",
         dataset_id="ml1m_recent",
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
fm = FeatureMap("ml1m_recent", a.out); fm.load(fmj, {"embedding_dim": 16})
print("vocab_sum =", sum(v["vocab_size"] for v in fm.features.values()))
