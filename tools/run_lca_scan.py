#!/usr/bin/env python3
"""LCA 压缩率扫描 + 显存/吞吐实测（改进方案 A 的核心实验）。

## 这个实验回答什么问题

论文把 LCA 的压缩率 `r` **固定为 0.5**，只说"参数减半、精度几乎不掉"，
但**从来没验证过 r 该取多少**。作者为什么选 0.5？0.25 行不行？1.0（全秩）是不是更好？

本脚本扫 4 档 r，同时测三个维度：

| 维度 | 性质 | 需要几个种子 |
|---|---|---|
| 参数量 | **确定性**（结构决定） | 1 |
| 显存峰值 | **确定性**（同配置同结果） | 1 |
| 吞吐（样本/秒） | 近似确定性（有小波动） | 1（可跑 3 次取中位数） |
| AUC | **随机性**（受种子影响） | 多（本脚本先跑 1，量级参考） |

**关键**：前三个维度跑一次就永远一样，所以这个实验**不需要多种子**。

## 两套配置不能混用（这是最容易出错的地方）

| 组 | expid 前缀 | 层数 | 对齐谁 | 参数量（r=0.5） |
|---|---|---|---|---|
| **5 层组** | `FCNv2_C_r*` | exp=4 / lin=1 | 作者日志 `_016` | 16,532,562 |
| **9 层组** | `FCNv2_C_9L_r*` | exp=4 / lin=5 | 论文 Table 5 的 FCNp | 18,100,050 |

**论文 Table 5 报的是 9 层单子网口径**（1,764,049 / 3,510,625），
而我们报的是双子网总参数。混用会得出错误的"减半"结论。

## 用法
    python3 tools/run_lca_scan.py --group 9L --workdir . --gpu 0
    python3 tools/run_lca_scan.py --group 5L --workdir . --gpu 0
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time

# 两套配置
GROUPS = {
    "5L": {
        "prefix": "FCNv2_C_r",
        "ratios": {"0.25": "FCNv2_C_r025", "0.5": "FCNv2_C_base",
                   "0.75": "FCNv2_C_r075", "1.0": "FCNv2_C_r100"},
        "layers": "exp=4 / lin=1",
        "align": "作者日志 _016（16,532,562）",
    },
    "9L": {
        "prefix": "FCNv2_C_9L_r",
        "ratios": {"0.25": "FCNv2_C_9L_r025", "0.5": "FCNv2_C_9L_r050",
                   "0.75": "FCNv2_C_9L_r075", "1.0": "FCNv2_C_9L_r100"},
        "layers": "exp=4 / lin=5",
        "align": "论文 Table 5 的 FCNp（18,100,050）",
    },
}

# 各档的期望参数量（已实测验证，用于闸门）
EXPECT = {
    "5L": {"0.25": 15556002, "0.5": 16532562, "0.75": 17509122, "1.0": 18473202},
    "9L": {"0.25": 16342242, "0.5": 18100050, "0.75": 19857858, "1.0": 21593202},
}


def parse_log(txt):
    """解析训练日志。"""
    out = {}
    m = re.search(r"Total number of parameters:\s*(\d+)", txt)
    out["n_params"] = int(m.group(1)) if m else None

    mv = re.search(r"Validation evaluation.*?Metrics\] logloss: ([\d.]+) - AUC: ([\d.]+)", txt, re.S)
    mt = re.search(r"Test evaluation.*?Metrics\] logloss: ([\d.]+) - AUC: ([\d.]+)", txt, re.S)
    out["valid_auc"] = float(mv.group(2)) if mv else None
    out["valid_logloss"] = float(mv.group(1)) if mv else None
    out["test_auc"] = float(mt.group(2)) if mt else None
    out["test_logloss"] = float(mt.group(1)) if mt else None

    m = re.search(r"Epoch==(\d+) early stop", txt)
    out["early_stop_epoch"] = int(m.group(1)) if m else None
    out["epochs_end_lines"] = len(re.findall(r"Epoch=\d+ end", txt))

    # 每轮耗时（用 end 差分，fuxictr 只打一次 start）
    from datetime import datetime
    st = re.findall(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+) .*?Epoch=(\d+) start", txt)
    en = re.findall(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+) .*?Epoch=(\d+) end", txt)
    S = {int(e): datetime.strptime(x, "%Y-%m-%d %H:%M:%S,%f") for x, e in st}
    E = {int(e): datetime.strptime(x, "%Y-%m-%d %H:%M:%S,%f") for x, e in en}
    secs = []
    prev = S.get(1)
    for i in sorted(E):
        if prev and E[i] >= prev:
            secs.append((E[i] - prev).total_seconds())
        prev = E[i]
    out["epoch_seconds"] = secs
    out["mean_epoch_seconds"] = (sum(secs) / len(secs)) if secs else None

    # 吞吐：从 tqdm 的最后一条读 it/s
    its = re.findall(r"([\d.]+)it/s\]", txt)
    out["last_iters_per_sec"] = float(its[-1]) if its else None

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, choices=sorted(GROUPS.keys()))
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--repo", default=None)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--ratios", default=None,
                    help="只跑指定档，逗号分隔，如 0.25,0.5")
    ap.add_argument("--skip-existing", action="store_true", default=True)
    args = ap.parse_args()

    workdir = os.path.abspath(args.workdir)
    repo = args.repo or os.path.join(workdir, "code", "FCN_repo")
    data_root = args.data_root or os.path.join(workdir, "data")
    h5_dir = "Criteo_x4_10_h5"

    g = GROUPS[args.group]
    ratios = list(g["ratios"].keys())
    if args.ratios:
        want = [x.strip() for x in args.ratios.split(",")]
        ratios = [r for r in ratios if r in want]

    print("=" * 74)
    print("LCA 压缩率扫描 — %s 组" % args.group)
    print("  层数配置 : %s" % g["layers"])
    print("  对齐目标 : %s" % g["align"])
    print("  扫描档位 : %s" % ratios)
    print("  种子     : %d" % args.seed)
    print("=" * 74, flush=True)

    out_base = os.path.join(workdir, "runs", "lca_%s" % args.group)
    os.makedirs(out_base, exist_ok=True)

    results = []
    for r in ratios:
        expid = g["ratios"][r]
        run_dir = os.path.join(out_base, "r%s" % r.replace(".", ""))
        os.makedirs(run_dir, exist_ok=True)

        rj = os.path.join(run_dir, "result.json")
        fixed_rj = os.path.join(run_dir, "result_fixed.json")
        expected = EXPECT[args.group][r]
        if args.skip_existing and os.path.exists(rj):
            try:
                d = json.load(open(rj))
                if (d.get("rc") == 0 and d.get("seed") == args.seed
                        and d.get("n_params") == expected and d.get("fit_memory")
                        and d.get("valid_auc") is not None and d.get("test_auc") is not None):
                    print("[skip] r=%s 已完成" % r, flush=True)
                    results.append(d)
                    continue
            except Exception:
                pass

        # 准备配置
        cfg_dir = os.path.join(run_dir, "config")
        os.makedirs(cfg_dir, exist_ok=True)
        # dataset_config 用作者仓库的（含原始数据集定义），
        # model_config 用**项目**的（含我们新增的 LCA / BSW 等 20 个 expid）。
        # 作者仓库的 model_config 只有 7 个原始 expid，没有 FCNv2_C_r025 等。
        shutil.copy(os.path.join(repo, "config", "dataset_config.yaml"),
                    os.path.join(cfg_dir, "dataset_config.yaml"))
        proj_mc = os.path.join(workdir, "code", "configs", "model_config.yaml")
        if not os.path.exists(proj_mc):
            print("!! 项目 model_config 不存在: %s" % proj_mc, flush=True)
            sys.exit(2)
        shutil.copy(proj_mc, os.path.join(cfg_dir, "model_config.yaml"))

        import yaml
        mp = os.path.join(cfg_dir, "model_config.yaml")
        mc = yaml.safe_load(open(mp, encoding="utf-8"))
        if expid not in mc:
            print("!! model_config 缺 %s" % expid, flush=True)
            continue
        mc[expid]["seed"] = args.seed
        mc[expid]["epochs"] = args.epochs
        mc[expid]["model_root"] = os.path.join(run_dir, "checkpoints") + "/"
        mc[expid]["dataset_id"] = h5_dir
        yaml.safe_dump(mc, open(mp, "w", encoding="utf-8"),
                       allow_unicode=True, sort_keys=False)

        # 补 dataset_config
        dp = os.path.join(cfg_dir, "dataset_config.yaml")
        dc = yaml.safe_load(open(dp, encoding="utf-8"))
        if h5_dir not in dc:
            src = dc["Criteo_x4_001"]
            new = {"data_format": "h5",
                   "data_root": data_root.rstrip("/") + "/",
                   "dataset_id": h5_dir,
                   "train_data": os.path.join(data_root, h5_dir, "train.h5"),
                   "valid_data": os.path.join(data_root, h5_dir, "valid.h5"),
                   "test_data": os.path.join(data_root, h5_dir, "test.h5")}
            dc[h5_dir] = new
            yaml.safe_dump(dc, open(dp, "w", encoding="utf-8"),
                           allow_unicode=True, sort_keys=False)

        # 启动
        log_path = os.path.join(run_dir, "train.log")
        cmd = [sys.executable, "-X", "utf8",
               os.path.join(workdir, "tools", "run_expid_fixed.py"),
               "--config", cfg_dir, "--expid", expid,
               "--gpu", args.gpu, "--repo", repo,
               "--result-json", fixed_rj, "--expected-params", str(expected),
               "--measure-fit-memory"]
        print("\n[run] r=%s (%s)" % (r, expid), flush=True)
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
            with open(fixed_rj, encoding="utf-8") as f:
                fixed = json.load(f)
            if fixed["expid"] != expid or fixed["seed"] != args.seed:
                raise RuntimeError(f"Unexpected result identity for {expid}: {fixed_rj}")
            info["n_params"] = fixed["n_params"]
            info["fit_memory"] = fixed["fit_memory"]
            for split in ("valid", "test"):
                info[f"{split}_auc"] = fixed[split].get("AUC")
                info[f"{split}_logloss"] = fixed[split].get("logloss")
        info.update({"group": args.group, "ratio": float(r), "expid": expid,
                     "seed": args.seed, "rc": proc.returncode,
                     "elapsed_minutes": elapsed})

        # 参数量闸门
        exp = EXPECT[args.group].get(r)
        info["n_params_expected"] = exp
        if info["n_params"] and exp:
            info["n_params_ok"] = (info["n_params"] == exp)
            mark = "OK" if info["n_params_ok"] else "MISMATCH(期望 %d)" % exp
            print("  params=%d [%s]  valid=%.6f  test=%.6f  (%.1f 分钟)"
                  % (info["n_params"], mark,
                     info["valid_auc"] or -1, info["test_auc"] or -1, elapsed),
                  flush=True)
        else:
            print("  !! 参数量未解析或期望值缺失", flush=True)
            print("\n".join(txt.strip().split("\n")[-12:]), flush=True)

        json.dump(info, open(rj, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        results.append(info)

    # 汇总表
    print()
    print("=" * 74)
    print("汇总 — %s 组" % args.group)
    print("=" * 74)
    print("%-6s %-12s %-12s %-12s %-10s %s"
          % ("r", "总参数", "valid AUC", "test AUC", "s/epoch", "参数量校验"))
    base = next((x for x in results if x["ratio"] == 0.5), None)
    for x in sorted(results, key=lambda y: y["ratio"]):
        chk = "✅" if x.get("n_params_ok") else "❌"
        _np = x.get("n_params")
        print("%-6s %-12s %-12.6f %-12.6f %-10s %s"
              % (x["ratio"], f"{_np:,}" if _np else "N/A",
                 x.get("valid_auc") or -1, x.get("test_auc") or -1,
                 ("%.1f" % x["mean_epoch_seconds"]) if x.get("mean_epoch_seconds") else "-",
                 chk))

    if base and base.get("n_params_ok") and base.get("valid_auc") is not None:
        print()
        print("相对 r=0.5 的变化：")
        for x in sorted(results, key=lambda y: y["ratio"]):
            if x is base or not x.get("n_params_ok") or x.get("valid_auc") is None:
                continue
            if not x.get("n_params") or not base.get("n_params"):
                continue
            dp = (x["n_params"] / base["n_params"] - 1) * 100
            da = ((x.get("valid_auc") or 0) - (base.get("valid_auc") or 0)) * 100
            print("  r=%-5s 参数 %+6.2f%%   valid AUC %+.4f pp"
                  % (x["ratio"], dp, da))

    summary_path = os.path.join(out_base, "summary.json")
    json.dump(results, open(summary_path, "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    print("\n汇总已写入: %s" % summary_path)
    if not results or any(x.get("rc") != 0 or not x.get("n_params_ok")
                          or not x.get("fit_memory") or x.get("valid_auc") is None
                          or x.get("test_auc") is None for x in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
