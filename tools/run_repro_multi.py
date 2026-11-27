#!/usr/bin/env python3
"""多数据集 FCN 复现 runner（Criteo / Avazu / iPinYou / KKBox）。

## 与 run_e0_baseline_v2.py 的关系
`run_e0_baseline_v2.py` 是 **Criteo 专用**（硬编码 FCNv2_Criteo、Criteo_x4_10_h5）。
本脚本把它泛化到四个数据集，其余机制（补 dataset_config、参数量闸门、
日志解析、失败归档）全部沿用。

## 为什么必须补 dataset_config
作者仓库的 `dataset_config.yaml` 里只有 **CSV 版**的条目：
    Avazu_x4 / Criteo_x4_001 / iPinYou_x1_csv / KKBox_csv / ML_1M_7_x1 / KDD12_x10
但 `model_config.yaml` 里 FCNv2_* 的 `dataset_id` 指向的是 **h5 版**：
    Avazu_x4_h5 / Criteo_x4_10_h5 / ...
作者本地有这些条目但没提交到仓库。不补就会报
    RuntimeError: dataset_id=Avazu_x4_h5 is not found in config

## 各数据集超参不同（来自作者 model_config.yaml，不能一套通吃）
| 数据集 | batch | emb | dropout | exp | lin | heads | batch_norm |
|---|---|---|---|---|---|---|---|
| Criteo  | 8192  | 16  | 0.1     | 4   | 1   | 1     | False      |
| Avazu   | 10000 | 16  | 0       | 4   | 4   | 4     | True       |
| iPinYou | 4096  | 16  | 0.3     | 0   | 4   | 2     | True       |
| KKBox   | 10000 | 128 | 0.2     | 4   | 0   | 1     | True       |

## 用法
    python3 tools/run_repro_multi.py --dataset avazu --seeds 2025 --workdir .
    python3 tools/run_repro_multi.py --dataset ipinyou --seeds 2025 --workdir .
    python3 tools/run_repro_multi.py --dataset kkbox --seeds 2025 --workdir .
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time

# 数据集 -> (model_config 里的 expid, h5 目录名, CSV 版 dataset_config key)
DATASET_CFG = {
    "criteo":  ("FCNv2_Criteo",          "Criteo_x4_10_h5", "Criteo_x4_001"),
    "avazu":   ("FCNv2_Avazu",           "Avazu_x4_h5",     "Avazu_x4"),
    "ipinyou": ("FCNv2_iPinYou_x1_csv",  "iPinYou_h5",      "iPinYou_x1_csv"),
    "kkbox":   ("FCNv2_KKBox_csv",       "KKBox_x1_h5",     "KKBox_csv"),
    "ml1m":    ("FCNv2_ML_1M",           "ML_1M_7_x1_h5",   "ML_1M_7_x1"),
}


def parse_log(txt):
    """从 train.log 解析关键指标。

    注意：fuxictr 只打一次 `Epoch=1 start`，后续只有 `end`。
    所以每轮耗时必须用 end 差分，不能用 start。
    """
    out = {}
    # 参数量
    m = re.search(r"Total number of parameters:\s*(\d+)", txt)
    out["n_params"] = int(m.group(1)) if m else None

    # 逐轮 AUC（格式：AUC: X - logloss: Y）
    ep_auc = [float(x) for x in re.findall(r"\[Metrics\] AUC: ([\d.]+) - logloss", txt)]
    out["epoch_auc"] = ep_auc

    # 最终评估（格式相反：logloss: X - AUC: Y）
    mv = re.search(r"Validation evaluation.*?Metrics\] logloss: ([\d.]+) - AUC: ([\d.]+)", txt, re.S)
    mt = re.search(r"Test evaluation.*?Metrics\] logloss: ([\d.]+) - AUC: ([\d.]+)", txt, re.S)
    out["valid_auc"] = float(mv.group(2)) if mv else None
    out["valid_logloss"] = float(mv.group(1)) if mv else None
    out["test_auc"] = float(mt.group(2)) if mt else None
    out["test_logloss"] = float(mt.group(1)) if mt else None

    # 早停轮次
    m = re.search(r"Epoch==(\d+) early stop", txt)
    out["early_stop_epoch"] = int(m.group(1)) if m else None

    # end 行数
    out["epochs_end_lines"] = len(re.findall(r"Epoch=\d+ end", txt))

    # lr 衰减（用 Evaluation @epoch 归属，不是 end 行）
    dec = []
    for mm in re.finditer(r"Reduce learning rate on plateau: ([\d.]+)", txt):
        ev = re.findall(r"Evaluation @epoch (\d+)", txt[:mm.start()])
        dec.append({"epoch": int(ev[-1]) if ev else None, "lr": float(mm.group(1))})
    out["lr_decay"] = dec

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(DATASET_CFG.keys()))
    ap.add_argument("--seeds", required=True, help="逗号分隔，如 2025 或 2025,2026")
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--repo", default=None)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--epochs", type=int, default=100,
                    help="安全上限；作者实际靠早停结束")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--expected-params", type=int, help="exact parameter gate passed to the training runner")
    ap.add_argument("--original-model", action="store_true")
    args = ap.parse_args()

    workdir = os.path.abspath(args.workdir)
    repo = args.repo or os.path.join(workdir, "code", "FCN_repo")
    data_root = args.data_root or os.path.join(workdir, "data")

    expid, h5_dir, csv_key = DATASET_CFG[args.dataset]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    print("=" * 70)
    print("数据集: %s" % args.dataset)
    print("  expid      : %s" % expid)
    print("  h5 目录    : %s" % h5_dir)
    print("  CSV 版 key : %s" % csv_key)
    print("  种子       : %s" % seeds)
    print("=" * 70, flush=True)

    # 检查 h5 是否存在
    h5_path = os.path.join(data_root, h5_dir, "train.h5")
    if not os.path.exists(h5_path):
        print("!! h5 不存在: %s" % h5_path, flush=True)
        sys.exit(2)

    out_base = os.path.join(workdir, "runs", "repro_%s" % args.dataset)
    os.makedirs(out_base, exist_ok=True)

    results = []
    for seed in seeds:
        run_name = "%s_seed%d" % (args.dataset, seed)
        run_dir = os.path.join(out_base, run_name)
        os.makedirs(run_dir, exist_ok=True)

        # 已完成则跳过
        rj = os.path.join(run_dir, "result.json")
        if os.path.exists(rj):
            try:
                d = json.load(open(rj))
                if (d.get("rc") == 0 and d.get("valid_auc") is not None
                        and d.get("test_auc") is not None and d.get("n_params")
                        and (args.expected_params is None or d["n_params"] == args.expected_params)
                        and (not args.original_model or d.get("model_identity") == "src.FCNv2.FCNv2")):
                    print("[skip] %s 已完成 (valid=%.6f test=%.6f)"
                          % (run_name, d["valid_auc"], d["test_auc"]), flush=True)
                    results.append(d)
                    continue
            except Exception:
                pass

        # 准备配置目录
        cfg_dir = os.path.join(run_dir, "config")
        os.makedirs(cfg_dir, exist_ok=True)
        for fn in ("dataset_config.yaml", "model_config.yaml"):
            shutil.copy(os.path.join(repo, "config", fn), os.path.join(cfg_dir, fn))

        import yaml
        # --- 改 model_config：seed + epochs + model_root ---
        mp = os.path.join(cfg_dir, "model_config.yaml")
        mc = yaml.safe_load(open(mp, encoding="utf-8"))
        if expid not in mc:
            print("!! model_config 里没有 %s" % expid, flush=True)
            sys.exit(2)
        mc[expid]["seed"] = seed
        mc[expid]["epochs"] = args.epochs
        mc[expid]["model_root"] = os.path.join(run_dir, "checkpoints") + "/"
        # 【关键】作者 model_config 里 FCNv2_* 的 dataset_id 有的指向 CSV 版
        # （如 FCNv2_KKBox_csv -> KKBox_csv），必须强制改成 h5 版目录名，
        # 否则 load_config 合并后 data_format 仍是 csv，会去读不存在的 CSV 路径。
        old_ds = mc[expid].get("dataset_id")
        mc[expid]["dataset_id"] = h5_dir
        if old_ds != h5_dir:
            print("  [fix] dataset_id: %s -> %s" % (old_ds, h5_dir), flush=True)
        yaml.safe_dump(mc, open(mp, "w", encoding="utf-8"),
                       allow_unicode=True, sort_keys=False)

        # --- 补 dataset_config：h5 版条目 ---
        dp = os.path.join(cfg_dir, "dataset_config.yaml")
        dc = yaml.safe_load(open(dp, encoding="utf-8"))
        if h5_dir not in dc:
            src = dc[csv_key]
            new = dict(src)
            new["data_format"] = "h5"
            new["data_root"] = data_root.rstrip("/") + "/"
            new["dataset_id"] = h5_dir
            for k in ("feature_cols", "label_col", "min_categr_count"):
                new.pop(k, None)
            # 【关键】H5DataLoader 从 params["train_data"] 取 h5 文件路径，
            # 若为 None 会报 TypeError: can only concatenate str (not "NoneType")。
            _h5dir = os.path.join(data_root, h5_dir)
            new["train_data"] = os.path.join(_h5dir, "train.h5")
            new["valid_data"] = os.path.join(_h5dir, "valid.h5")
            new["test_data"] = os.path.join(_h5dir, "test.h5")
            dc[h5_dir] = new
            yaml.safe_dump(dc, open(dp, "w", encoding="utf-8"),
                           allow_unicode=True, sort_keys=False)
            print("  [fix] dataset_config 缺 %s，已按 h5 口径补出" % h5_dir, flush=True)

        # --- 启动训练 ---
        log_path = os.path.join(run_dir, "train.log")
        # 必须用 run_expid_fixed.py：官方 run_expid.py 导入了 fuxictr 2.0.1
        # 不存在的 delete_model_files，会直接 ImportError。
        # fixed 版从 config 里读 data_root / dataset_id，不需要命令行传。
        cmd = [
            sys.executable, "-X", "utf8",
            os.path.join(workdir, "tools", "run_expid_fixed.py"),
            "--config", cfg_dir,
            "--expid", expid,
            "--gpu", args.gpu,
            "--repo", repo,
            "--result-json", os.path.join(run_dir, "result_fixed.json"),
        ]
        if args.original_model:
            cmd.append("--original-model")
        if args.expected_params is not None:
            cmd.extend(["--expected-params", str(args.expected_params)])
        print("[run] %s" % run_name, flush=True)
        print("      cmd: %s" % " ".join(cmd), flush=True)

        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = args.gpu
        t0 = time.time()
        with open(log_path, "w", encoding="utf-8") as lf:
            proc = subprocess.run(cmd, cwd=repo, stdout=lf,
                                  stderr=subprocess.STDOUT, env=env)
        elapsed = (time.time() - t0) / 60

        txt = open(log_path, encoding="utf-8", errors="replace").read()
        info = parse_log(txt)
        if proc.returncode == 0:
            with open(os.path.join(run_dir, "result_fixed.json"), encoding="utf-8") as f:
                fixed = json.load(f)
            if (fixed["expid"], fixed["dataset_id"], fixed["seed"]) != (expid, h5_dir, seed):
                raise RuntimeError(f"Result identity mismatch for {run_name}")
            info["n_params"] = fixed["n_params"]
            info["model_identity"] = fixed["model_identity"]
            if args.original_model and info["model_identity"] != "src.FCNv2.FCNv2":
                raise RuntimeError(f"Wrong model class: {info['model_identity']}")
            for split in ("valid", "test"):
                info[f"{split}_auc"] = fixed[split].get("AUC")
                info[f"{split}_logloss"] = fixed[split].get("logloss")
        info.update({"dataset": args.dataset, "seed": seed,
                     "expid": expid, "rc": proc.returncode,
                     "elapsed_minutes": elapsed})

        # 参数量闸门：必须 > 0 且合理
        if info["n_params"] is None:
            print("  !! 未解析到参数量，日志尾部：", flush=True)
            print("\n".join(txt.strip().split("\n")[-15:]), flush=True)
        else:
            print("  params=%d  valid=%.6f  test=%.6f  (%.1f 分钟)"
                  % (info["n_params"],
                     info["valid_auc"] or -1, info["test_auc"] or -1, elapsed),
                  flush=True)

        json.dump(info, open(rj, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        results.append(info)

    # 汇总
    print()
    print("=" * 70)
    print("汇总: %s" % args.dataset)
    print("=" * 70)
    print("%-8s %-12s %-12s %-12s %s" % ("seed", "params", "valid AUC", "test AUC", "轮数"))
    for r in results:
        print("%-8s %-12s %-12.6f %-12.6f %s" % (
            r.get("seed"), r.get("n_params"),
            r.get("valid_auc") or -1, r.get("test_auc") or -1,
            r.get("early_stop_epoch") or r.get("epochs_end_lines")))

    if len(results) >= 2:
        import statistics
        va = [r["valid_auc"] for r in results if r.get("valid_auc")]
        if len(va) >= 2:
            print()
            print("  valid AUC: mean=%.6f  sd=%.6f  (n=%d)"
                  % (statistics.mean(va), statistics.stdev(va), len(va)))

    summary_path = os.path.join(out_base, "summary.json")
    json.dump(results, open(summary_path, "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    print("\n汇总已写入: %s" % summary_path)
    if not results or any(r.get("rc") != 0 or not r.get("n_params")
                          or (args.expected_params is not None and r["n_params"] != args.expected_params)
                          or any(r.get(k) is None for k in ("valid_auc", "valid_logloss", "test_auc", "test_logloss"))
                          for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
