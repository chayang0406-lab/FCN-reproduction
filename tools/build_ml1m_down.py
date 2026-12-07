"""负采样版本的 ML-1M：训练集保留全部正例、只保留 10% 负例；
验证/测试集保持全量（模拟真实部署分布）。

用于检验：负采样如何扭曲概率、修正公式是否有效、
事后校准能否替代修正公式。
"""
import argparse, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--raw", default="/tmp/ml1m_raw/ml-1m")
ap.add_argument("--csv-dir", default="/tmp/ml1m_down_csv")
ap.add_argument("--out", default="/tmp/ml1m_down_h5")
ap.add_argument("--neg-rate", type=float, default=0.1)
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
train_all = [rows[i] for i in idx[:n_tr]]
valid = [rows[i] for i in idx[n_tr:n_tr+n_va]]
test = [rows[i] for i in idx[n_tr+n_va:]]

# 训练集负采样
pos = [r for r in train_all if r[7] == 1]
neg = [r for r in train_all if r[7] == 0]
keep_neg = rng.choice(len(neg), size=int(len(neg)*a.neg_rate), replace=False)
train = pos + [neg[i] for i in keep_neg]
rng.shuffle(train)
print("原始训练 %d（正 %d / 负 %d）→ 负采样后 %d（正 %d / 负 %d）" % (
    len(train_all), len(pos), len(neg), len(train), len(pos), len(keep_neg)))
print("基准率：采样前 %.2f%% → 采样后 %.2f%% | 测试集保持 %.2f%%" % (
    np.mean([r[7] for r in train_all])*100, np.mean([r[7] for r in train])*100,
    np.mean([r[7] for r in test])*100))

hdr = "user_id,movie_id,gender,age,occupation,genre,year,label\n"
for name, part in (("train", train), ("valid", valid), ("test", test)):
    with open(os.path.join(a.csv_dir, name + ".csv"), "w") as f:
        f.write(hdr)
        for r in part:
            f.write("%s,%s,%s,%s,%s,%s,%s,%d\n" % r[:8])
spec = dict(label_col={"dtype": "float", "name": "label"}, min_categr_count=2,
    feature_cols=[
        {"active": True, "dtype": "str", "type": "categorical",
         "name": ["user_id", "movie_id", "gender", "age", "occupation", "year"]},
        {"active": True, "dtype": "str", "type": "sequence", "encoder": "MaskedSumPooling",
         "max_len": 3, "name": "genre"}])
p = dict(data_format="csv", data_root=os.path.dirname(a.csv_dir.rstrip("/")) + "/",
         dataset_id="ml1m_down",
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
fm = FeatureMap("ml1m_down", a.out); fm.load(fmj, {"embedding_dim": 16})
print("vocab_sum =", sum(v["vocab_size"] for v in fm.features.values()))
