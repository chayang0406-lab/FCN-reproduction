"""异质负采样的第二个分段键：年龄（<=25 岁 vs >25 岁）。

用于验证第十七章的结论不依赖于 gender 这个特定划分。
"""
import argparse, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--raw", default="/tmp/ml1m_raw/ml-1m")
ap.add_argument("--csv-dir", default="/tmp/ml1m_hetage_csv")
ap.add_argument("--out", default="/tmp/ml1m_hetage_h5")
ap.add_argument("--w-young", type=float, default=0.10)
ap.add_argument("--w-old", type=float, default=0.02)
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
    uid, mid, rating, _ts = line.rstrip("\n").split("::")
    if uid not in users or mid not in movies: continue
    g, age, occ = users[uid]; genres, year = movies[mid]
    rows.append((uid, mid, g, age, occ, "|".join(genres), year, 1 if int(rating) >= 4 else 0))
rng = np.random.default_rng(2025); idx = rng.permutation(len(rows))
n = len(rows); n_tr, n_va = int(n*0.8), int(n*0.1)
train_all = [rows[i] for i in idx[:n_tr]]; valid = [rows[i] for i in idx[n_tr:n_tr+n_va]]; test = [rows[i] for i in idx[n_tr+n_va:]]

young = lambda r: int(r[3]) <= 25
pos_y = [r for r in train_all if r[7]==1 and young(r)];  pos_o = [r for r in train_all if r[7]==1 and not young(r)]
neg_y = [r for r in train_all if r[7]==0 and young(r)];  neg_o = [r for r in train_all if r[7]==0 and not young(r)]
keep_y = rng.choice(len(neg_y), size=int(len(neg_y)*a.w_young), replace=False)
keep_o = rng.choice(len(neg_o), size=int(len(neg_o)*a.w_old), replace=False)
train = pos_y + pos_o + [neg_y[i] for i in keep_y] + [neg_o[i] for i in keep_o]
rng.shuffle(train)
print("训练集: 正 %d、负(young w=%.2f) %d、负(old w=%.2f) %d → 共 %d" % (
    len(pos_y)+len(pos_o), a.w_young, len(keep_y), a.w_old, len(keep_o), len(train)))
print("分段基准率（测试集）: young %.4f | old %.4f" % (
    np.mean([r[7] for r in test if young(r)]), np.mean([r[7] for r in test if not young(r)])))

hdr = "user_id,movie_id,gender,age,occupation,genre,year,label\n"
for name, part in (("train", train), ("valid", valid), ("test", test)):
    with open(os.path.join(a.csv_dir, name + ".csv"), "w") as f:
        f.write(hdr)
        for r in part: f.write("%s,%s,%s,%s,%s,%s,%s,%d\n" % r[:8])
spec = dict(label_col={"dtype": "float", "name": "label"}, min_categr_count=2,
    feature_cols=[
        {"active": True, "dtype": "str", "type": "categorical",
         "name": ["user_id","movie_id","gender","age","occupation","year"]},
        {"active": True, "dtype": "str", "type": "sequence", "encoder": "MaskedSumPooling",
         "max_len": 3, "name": "genre"}])
p = dict(data_format="csv", data_root=os.path.dirname(a.csv_dir.rstrip("/")) + "/",
         dataset_id="ml1m_hetage",
         train_data=os.path.join(a.csv_dir,"train.csv"), valid_data=os.path.join(a.csv_dir,"valid.csv"),
         test_data=os.path.join(a.csv_dir,"test.csv"),
         label_col=spec["label_col"], min_categr_count=spec["min_categr_count"],
         feature_cols=spec["feature_cols"], data_block_size=0, verbose=0)
from fuxictr.preprocess import FeatureProcessor, build_dataset
from fuxictr.features import FeatureMap
os.makedirs(a.out, exist_ok=True)
fmj = os.path.join(a.out, "feature_map.json")
if os.path.exists(fmj): os.remove(fmj)
fe = FeatureProcessor(**p)
p["train_data"], p["valid_data"], p["test_data"] = build_dataset(fe, **p)
fm = FeatureMap("ml1m_hetage", a.out); fm.load(fmj, {"embedding_dim": 16})
print("vocab_sum =", sum(v["vocab_size"] for v in fm.features.values()))
