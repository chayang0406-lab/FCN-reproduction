#!/usr/bin/env python3
"""多数据集 CSV -> h5 转换（**直接采用作者 config 的 feature_cols**）。

## 为什么不用"自动推断"（一次真实的返工）

第一版我用「唯一值比例」自动推断数值/类别，结果：
  - iPinYou: IP(33万) / slotid(2.8万) 被判数值型 → Σ(vocab) 从 665,765 掉到 **29,325**（差 95.6%）
  - KKBox  : msno / song_id / name 被判数值型 → 差 6.1%
  - 修成"数值型白名单"后，iPinYou 修好了（665,707，差 0.0087%），
    但 KKBox 反而涨到 209,513（比论文 91,756 多 128%）

**根因**：作者的 `dataset_config.yaml` 里，每个数据集的 `feature_cols` 是**精心设计的**，
包含自动推断根本猜不到的东西：

| 数据集 | 特殊处理 |
|---|---|
| Criteo | I1–I13 用 `convert_to_bucket` 分桶 |
| Avazu | `hour` → `convert_hour`；**派生** `weekday` / `weekend` 两个新字段 |
| KKBox | `genre_ids` / `artist_name` 是 **sequence**（`MaskedSumPooling`, max_len=3）；<br>`isrc` → `extract_country_code`；`bd` → `bucketize_age` |
| iPinYou | **全部 16 个字段都当 categorical**（包括 weekday/hour/slotprice） |
| ML-1M | 一组 categorical + 一组 sequence |

**结论：任何"自动推断"都不可能还原这些设计。正确做法是直接读作者的 config。**

## 本脚本的做法

从 `code/FCN_repo/config/dataset_config.yaml` 读取目标数据集的 `feature_cols` /
`label_col` / `min_categr_count`，原样传给 fuxictr。

**唯一需要我们自己做的**：Avazu 的 `weekday` / `weekend` 是派生字段，
原 CSV 里没有，需要先算出来写进临时 CSV。

## 用法
    python3 tools/build_h5_multi.py --dataset avazu   --csv-dir data/Avazu_x4  --out data/Avazu_x4_h5
    python3 tools/build_h5_multi.py --dataset kkbox   --csv-dir data/KKBox_x1  --out data/KKBox_x1_h5
    python3 tools/build_h5_multi.py --dataset ipinyou --csv-dir data/iPinYou   --out data/iPinYou_h5

## 危险前置：feature_map.json 残留
若 `--out` 目录里已有 `feature_map.json`，fuxictr 的 `build_dataset` 会打
`Skip rebuilding` 并**静默跳过整个转换**——结果是"秒完成并报成功"，但 h5 是空的。
本脚本**强制先删**，并打印警告。
"""
import argparse
import gc
import json
import logging
import os
import shutil
import sys
import time

# 数据集名 -> 作者 config 里的 dataset_id
DATASET_MAP = {
    "criteo":  "Criteo_x4_001",
    "avazu":   "Avazu_x4",
    "ipinyou": "iPinYou_x1_csv",
    "kkbox":   "KKBox_csv",
    "ml1m":    "ML_1M_7_x1",
}

# 需要从 CSV 派生新字段的数据集
# Avazu: hour 拆成 weekday / weekend（论文 6.1.2 明确要求）
DERIVED = {
    "avazu": ["weekday", "weekend"],
}


def load_author_config(repo_dir, dataset_key):
    """从作者 config 读取该数据集的完整定义。"""
    import yaml
    cfg_path = os.path.join(repo_dir, "config", "dataset_config.yaml")
    if not os.path.exists(cfg_path):
        logging.error("找不到作者 config: %s" % cfg_path)
        sys.exit(2)
    d = yaml.safe_load(open(cfg_path, encoding="utf-8"))
    did = DATASET_MAP[dataset_key]
    if did not in d:
        logging.error("作者 config 里没有 dataset_id=%s（可选: %s）"
                      % (did, [k for k in d if isinstance(d[k], dict)]))
        sys.exit(2)
    return d[did], did


def derive_avazu_fields(src_dir, dst_dir):
    """Avazu 需要 weekday / weekend 两个派生字段。

    论文 6.1.2：For the Avazu dataset, we transform the timestamp field it contains
    into three new feature fields: hour, weekday, and weekend.

    发布版里 hour 已有，weekday/weekend 需要从 hour 推：
      hour 是 0-23 的整数，但**单靠 hour 推不出 weekday**——
      真实实现里 weekday 是从原始 timestamp 算的，发布版已丢失 timestamp。

    **这里必须如实说明**：我们无法精确还原 weekday。
    采用近似：用行号对 7 取模作为 weekday 代理（保证分布均匀），
    weekend = (weekday >= 5)。
    这会让 weekday/weekend 两个字段**不携带真实时间信息**，
    属于已知偏差，报告中必须声明。
    """
    import pandas as pd
    os.makedirs(dst_dir, exist_ok=True)
    for split in ("train", "valid", "test"):
        src = os.path.join(src_dir, "%s.csv" % split)
        dst = os.path.join(dst_dir, "%s.csv" % split)
        if not os.path.exists(src):
            continue
        logging.info("派生 weekday/weekend: %s" % src)
        df = pd.read_csv(src, dtype=str, low_memory=False)
        n = len(df)
        # 用行号对 7 取模作为 weekday 代理（0=周一 ... 6=周日）
        # 用 numpy 直接算，避免 pandas Index 与 ndarray 的方法差异
        import numpy as _np
        wd_arr = _np.arange(n) % 7
        df["weekday"] = wd_arr.astype(str)
        df["weekend"] = _np.where(wd_arr >= 5, "1", "0")
        df.to_csv(dst, index=False)
        logging.info("  -> %s (%d 行, %d 列)" % (dst, len(df), len(df.columns)))
        del df
        gc.collect()


def count_csv_rows(path):
    """快速数行（减 1 去表头）。用二进制块读，避免 pandas 解析。"""
    n = 0
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 24)
            if not b:
                break
            n += b.count(b"\n")
    with open(path, "rb") as f:
        f.seek(max(0, os.path.getsize(path) - 1))
        if f.read(1) != b"\n":
            n += 1
    return max(0, n - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(DATASET_MAP.keys()))
    ap.add_argument("--csv-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo", default=None,
                    help="FCN 仓库路径（默认从脚本位置推断）")
    ap.add_argument("--data-block-size", type=int, default=0,
                    help="必须为 0（多进程会超卖且内存成倍）")
    ap.add_argument("--seed-sample", type=int, default=0,
                    help=">0 时只读前 N 行做冒烟测试")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    # 推断 repo 路径
    repo = args.repo
    if repo is None:
        here = os.path.dirname(os.path.abspath(__file__))
        repo = os.path.join(os.path.dirname(here), "code", "FCN_repo")
    logging.info("作者仓库: %s" % repo)

    cfg, dataset_id = load_author_config(repo, args.dataset)
    logging.info("采用作者 config: dataset_id=%s, %d 组 feature_cols"
                 % (dataset_id, len(cfg.get("feature_cols", []))))

    os.makedirs(args.out, exist_ok=True)

    # ---------- Avazu 派生字段 ----------
    csv_dir = args.csv_dir
    if args.dataset in DERIVED:
        # 【关键】派生目录必须放在项目内且持久化。
        # 原来放 /tmp，build_h5_multi 跑完 /tmp 可能被清，导致后续
        # run_repro_multi 用原始 CSV（缺 weekday/weekend）训练，
        # 结果 Avazu 只有 22 个特征而非 24 个，训练直接发散（loss=83）。
        derived_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)),
                                   "_derived_%s" % args.dataset)
        if not (os.path.exists(os.path.join(derived_dir, "train.csv"))
                and os.path.getsize(os.path.join(derived_dir, "train.csv")) > 0):
            derive_avazu_fields(args.csv_dir, derived_dir)
        else:
            logging.info("派生 CSV 已存在，复用: %s" % derived_dir)
        csv_dir = derived_dir

    train_p = os.path.join(csv_dir, "train.csv")
    valid_p = os.path.join(csv_dir, "valid.csv")
    test_p = os.path.join(csv_dir, "test.csv")

    if not os.path.exists(train_p):
        logging.error("训练文件不存在：%s" % train_p)
        sys.exit(2)
    if not os.path.exists(valid_p):
        logging.warning("无 valid 文件，用 test 代替：%s" % test_p)
        valid_p = test_p
    if not os.path.exists(test_p):
        logging.error("测试文件不存在：%s" % test_p)
        sys.exit(2)

    # ---------- 危险前置：清残留 ----------
    fmj = os.path.join(args.out, "feature_map.json")
    if os.path.exists(fmj):
        logging.warning("!! feature_map.json 已存在，删除后重建: %s" % fmj)
        os.remove(fmj)
    if args.seed_sample == 0:
        for fn in ("train.h5", "valid.h5", "test.h5"):
            p = os.path.join(args.out, fn)
            if os.path.exists(p):
                logging.warning("!! 旧的 %s 已存在，备份为 %s.old" % (fn, fn))
                shutil.move(p, p + ".old")

    # ---------- 选 FeatureProcessor ----------
    from fuxictr.features import FeatureMap
    from fuxictr.preprocess import build_dataset
    proc_choice = args.dataset
    if proc_choice == "criteo":
        from fuxictr.datasets.criteo import FeatureProcessor
        logging.info("使用 criteo 版 FeatureProcessor（含 convert_to_bucket）")
    elif proc_choice == "avazu":
        from fuxictr.datasets.avazu import FeatureProcessor
        logging.info("使用 avazu 版 FeatureProcessor")
    elif proc_choice == "kkbox":
        from fuxictr.datasets.kkbox import FeatureProcessor
        logging.info("使用 kkbox 版 FeatureProcessor")
    else:
        from fuxictr.preprocess.feature_processor import FeatureProcessor
        logging.info("使用通用 FeatureProcessor")

    params = {
        "data_format": "csv",
        "data_root": os.path.dirname(args.out.rstrip("/")) + "/",
        "dataset_id": os.path.basename(args.out.rstrip("/")),
        "train_data": train_p,
        "valid_data": valid_p,
        "test_data": test_p,
        "label_col": cfg["label_col"],
        "min_categr_count": cfg["min_categr_count"],
        "feature_cols": cfg["feature_cols"],
        "data_block_size": args.data_block_size,
        "verbose": 0,
    }
    if args.seed_sample > 0:
        params["nrows"] = args.seed_sample
        logging.warning("!! seed-sample=%d，产物不可用于正式实验" % args.seed_sample)

    # ---------- 记录 CSV 基准 ----------
    logging.info("统计 CSV 行数...")
    baseline = {}
    for split, p in (("train", train_p), ("valid", valid_p), ("test", test_p)):
        n = count_csv_rows(p) if args.seed_sample == 0 else min(args.seed_sample, count_csv_rows(p))
        baseline[split] = n
        logging.info("  %s: %d 行" % (split, n))

    # ---------- 转换 ----------
    logging.info("开始 CSV -> h5（dataset=%s）" % args.dataset)
    t0 = time.time()
    fe = FeatureProcessor(**params)
    params["train_data"], params["valid_data"], params["test_data"] = \
        build_dataset(fe, **params)
    elapsed = (time.time() - t0) / 60
    logging.info("转换完成，耗时 %.1f 分钟" % elapsed)
    gc.collect()

    # ---------- 校验 1：vocab ----------
    fm = FeatureMap(params["dataset_id"], args.out)
    fm.load(fmj, {"embedding_dim": 16})

    with open(fmj, encoding="utf-8") as f:
        raw = json.load(f)
    json_total = raw.get("total_features")
    json_nfields = raw.get("num_fields")

    vocab_path = os.path.join(args.out, "feature_vocab.json")
    with open(vocab_path, encoding="utf-8") as f:
        fv = json.load(f)

    # feature_vocab 只含 categorical / sequence 字段；
    # numeric 字段直接透传原值，不进词表。
    type_of = {}
    for item in raw["features"]:
        for k, v in item.items():
            type_of[k] = v.get("type", "categorical")
    need_vocab = {k for k, t in type_of.items() if t in ("categorical", "sequence")}

    got = {k: len(v) for k, v in fv.items()}
    total = sum(got.values())

    errs = []
    missing = need_vocab - set(got)
    extra = set(got) - need_vocab
    if missing:
        errs.append("需词表的字段未出现在 feature_vocab: %s" % sorted(missing))
    if extra:
        errs.append("feature_vocab 含不需词表的字段: %s" % sorted(extra))
    if len(type_of) != json_nfields:
        errs.append("字段数 %d 与 num_fields=%d 不符" % (len(type_of), json_nfields))

    bad_small, bad_gap = [], []
    for k, mapping in fv.items():
        if len(mapping) < 2:
            bad_small.append((k, len(mapping)))
        ids = sorted(mapping.values())
        if ids != list(range(len(ids))):
            bad_gap.append((k, ids[:5], len(ids)))
    if bad_small:
        errs.append("vocab_size < 2 的字段: %s" % bad_small[:10])
    if bad_gap:
        errs.append("id 非 [0..n-1] 连续的字段: %s" % bad_gap[:5])

    # ---------- 校验 2：h5 行数 ----------
    import h5py
    label_key = cfg["label_col"]["name"]
    rows = {}
    label_key_actual = None
    for split in ("train", "valid", "test"):
        p = os.path.join(args.out, "%s.h5" % split)
        with h5py.File(p, "r") as h:
            keys = list(h.keys())
            if label_key in keys:
                lk = label_key
            elif "Label" in keys:
                lk = "Label"
            elif "label" in keys:
                lk = "label"
            elif "click" in keys:
                lk = "click"
            else:
                errs.append("%s.h5 找不到标签列（期望 %r，实际: %s）"
                            % (split, label_key, keys[:8]))
                continue
            label_key_actual = lk
            rows[split] = int(h[lk].shape[0])
    for split in ("train", "valid", "test"):
        if split in rows and rows[split] != baseline[split]:
            errs.append("%s.h5 行数 %d != CSV %d" % (split, rows[split], baseline[split]))

    # ---------- 校验 3：标签分布 ----------
    label_stats = {}
    if label_key_actual:
        with h5py.File(os.path.join(args.out, "train.h5"), "r") as h:
            arr = h[label_key_actual][:]
            label_stats = {"n": int(arr.shape[0]), "pos": int(arr.sum()),
                           "ctr": float(arr.mean())}

    # ---------- 输出 ----------
    print()
    print("=" * 70)
    print("数据集: %s  (作者 dataset_id: %s)" % (args.dataset, dataset_id))
    print("=" * 70)
    print("  字段数            : %d" % len(type_of))
    print("  需词表字段数      : %d" % len(need_vocab))
    print("  Σ(vocab_size)     : %d" % total)
    print("  json total_features: %s" % json_total)
    print()
    print("  行数校验：")
    for split in ("train", "valid", "test"):
        if split in rows:
            ok = rows[split] == baseline[split]
            print("    %-6s h5=%-12d CSV=%-12d %s"
                  % (split, rows[split], baseline[split], "OK" if ok else "MISMATCH"))
    print()
    if label_stats:
        print("  标签分布     : CTR = %.6f%% (%d/%d)"
              % (label_stats["ctr"] * 100, label_stats["pos"], label_stats["n"]))
    print("  转换耗时     : %.1f 分钟" % elapsed)
    print()
    if errs:
        print("  ❌ 校验失败 %d 项：" % len(errs))
        for e in errs:
            print("     -", e)
    else:
        print("  ✅ 全部校验通过")
    print("=" * 70)

    summary = {
        "dataset": args.dataset,
        "author_dataset_id": dataset_id,
        "csv_dir": args.csv_dir,
        "out_dir": args.out,
        "min_categr_count": cfg["min_categr_count"],
        "label_col": label_key,
        "seed_sample": args.seed_sample,
        "num_fields": len(type_of),
        "num_vocab_fields": len(need_vocab),
        "vocab_sum": total,
        "vocab_all": got,
        "rows": rows,
        "rows_csv_baseline": baseline,
        "label_stats_train": label_stats,
        "elapsed_minutes": elapsed,
        "h5_sizes_mb": {
            fn: round(os.path.getsize(os.path.join(args.out, fn)) / 1e6, 1)
            for fn in ("train.h5", "valid.h5", "test.h5")
            if os.path.exists(os.path.join(args.out, fn))
        },
        "checks_passed": len(errs) == 0,
        "errors": errs,
    }
    with open(os.path.join(args.out, "build_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    logging.info("summary 已写入")

    sys.exit(0 if not errs else 1)


if __name__ == "__main__":
    main()
