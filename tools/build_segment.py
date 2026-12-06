"""按广告交易平台（adexchange）筛选出弱项分段，构建独立数据集。"""
import argparse, os
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="/tmp/ipy_raw")
ap.add_argument("--dst", default="/tmp/ipy_seg")
ap.add_argument("--values", default="705409,705410")
ap.add_argument("--dataset-id", default="ipy_seg")
a = ap.parse_args()
os.makedirs(a.dst, exist_ok=True)
vals = set(a.values.split(","))
tr = pd.read_csv(os.path.join(a.src, "train.csv"), dtype=str)
te = pd.read_csv(os.path.join(a.src, "test.csv"), dtype=str)
tr_s = tr[tr["adexchange"].isin(vals)].reset_index(drop=True)
te_s = te[te["adexchange"].isin(vals)].reset_index(drop=True)
print("训练 %d 条（原 %d）| 测试 %d 条（原 %d）" % (len(tr_s), len(tr), len(te_s), len(te)))
print("正例率: train %.3f%% | test %.3f%%" % (tr_s["click"].astype(float).mean()*100, te_s["click"].astype(float).mean()*100))
tr_s.to_csv(os.path.join(a.dst, "train.csv"), index=False)
te_s.to_csv(os.path.join(a.dst, "test.csv"), index=False)

spec = dict(label_col={"dtype": "float", "name": "click"}, min_categr_count=2,
    feature_cols=[{"active": True, "dtype": "str", "type": "categorical",
                   "name": ["weekday","hour","IP","region","city","adexchange","domain",
                            "slotid","slotwidth","slotheight","slotvisibility","slotformat",
                            "creative","advertiser","useragent","slotprice"]}])
p = dict(data_format="csv", data_root=os.path.dirname(a.dst.rstrip("/")) + "/",
         dataset_id=a.dataset_id, train_data=os.path.join(a.dst, "train.csv"),
         valid_data=os.path.join(a.dst, "test.csv"), test_data=os.path.join(a.dst, "test.csv"),
         label_col=spec["label_col"], min_categr_count=spec["min_categr_count"],
         feature_cols=spec["feature_cols"], data_block_size=0, verbose=0)
from fuxictr.preprocess import FeatureProcessor, build_dataset
from fuxictr.features import FeatureMap
fmj = os.path.join(a.dst, "feature_map.json")
if os.path.exists(fmj): os.remove(fmj)
fe = FeatureProcessor(**p)
p["train_data"], p["valid_data"], p["test_data"] = build_dataset(fe, **p)
fm = FeatureMap(a.dataset_id, a.dst); fm.load(fmj, {"embedding_dim": 16})
print("vocab_sum =", sum(v["vocab_size"] for v in fm.features.values()))
