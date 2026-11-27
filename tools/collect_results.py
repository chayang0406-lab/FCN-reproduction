#!/usr/bin/env python3
"""汇总所有实验，生成报告可直接引用的数据表。

用法：
    python3 tools/collect_results.py --workdir . --out docs/实测数据汇总.md
"""
import argparse
import glob
import re
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from parse_train_log import parse_log, is_complete


def collect_group(workdir, group):
    """收集一组实验（runs/<group>/*/train.log）。"""
    base = os.path.join(workdir, "runs", group)
    if not os.path.isdir(base):
        return []
    rows = []
    for d in sorted(glob.glob(os.path.join(base, "*/"))):
        log = os.path.join(d, "train.log")
        if not os.path.exists(log):
            continue
        name = os.path.basename(d.rstrip(os.sep))
        if name.startswith('_'):
            continue
        info = parse_log(log)
        info["run"] = os.path.basename(d.rstrip("/"))
        info["group"] = group
        rows.append(info)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    wd = os.path.abspath(args.workdir)
    runs_root = os.path.join(wd, "runs")
    groups = sorted([d for d in os.listdir(runs_root)
                     if os.path.isdir(os.path.join(runs_root, d))]) \
        if os.path.isdir(runs_root) else []

    lines = []
    def w(s=""):
        lines.append(s)
        print(s)

    w("# 实测数据汇总")
    w()
    w("> 本文件由 `tools/collect_results.py` 自动生成，所有数字直接解析自训练日志。")
    w("> **禁止手工修改**——改数据请重跑实验。")
    w()

    # ---------- 1. 所有 run 的明细 ----------
    w("## 1. 全部 run 明细")
    w()
    w("| 组 | run | 参数量 | valid AUC | test AUC | 轮数 | s/epoch | 状态 |")
    w("|---|---|---|---|---|---|---|---|")
    all_rows = []
    for g in groups:
        rows = collect_group(wd, g)
        all_rows.extend(rows)
        for r in rows:
            done = "✅" if is_complete(r) else ("❌报错" if r.get("has_traceback") else "⏳")
            w("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
                g, r["run"],
                f"{r['n_params']:,}" if r.get("n_params") else "-",
                ("%.6f" % r["valid_auc"]) if r.get("valid_auc") else "-",
                ("%.6f" % r["test_auc"]) if r.get("test_auc") else "-",
                r.get("early_stop_epoch") or r.get("epochs_end_lines") or "-",
                ("%.1f" % r["mean_epoch_seconds"]) if r.get("mean_epoch_seconds") else "-",
                done))
    w()

    # Only compare completed runs of the same Criteo baseline configuration.
    w("## 2. Criteo 基线的跨种子波动")
    w()
    w("历史统计固定为 2025–2028 四个种子。2029 补跑使用项目兼容入口，仅列于运行明细，不混入统计。")
    w("这里的标准差描述基线，不是配对改进的显著性门槛。")
    w()
    by_seed = {}
    for r in all_rows:
        match = re.fullmatch(r"e0_exp4_lin1_seed(\d+)", r["run"])
        if (r["group"] == "e0_baseline" and match and 2025 <= int(match[1]) <= 2028 and is_complete(r)
                and r.get("n_params") == 16532562 and not r.get("has_traceback")):
            by_seed[int(match[1])] = r
    w("| 指标 | 种子数 | 均值 | 样本标准差 | 极差 |")
    w("|---|---|---|---|---|")
    for label, key in (("验证 AUC", "valid_auc"), ("测试 AUC", "test_auc"),
                       ("验证 LogLoss", "valid_logloss"), ("测试 LogLoss", "test_logloss")):
        vals = [r[key] for r in by_seed.values() if r.get(key) is not None]
        if vals:
            sd = "%.2e" % statistics.stdev(vals) if len(vals) > 1 else "—"
            w("| %s | %d | %.6f | %s | %.6f |" % (label, len(vals), statistics.mean(vals), sd, max(vals) - min(vals)))
    w()

    # ---------- 4. LCA 参数量表 ----------
    w("## 3. LCA 压缩率 → 参数量（确定性，不依赖种子）")
    w()
    w("| 组 | r | 总参数 | 交叉网络参数 | 相对 r=0.5 |")
    w("|---|---|---|---|---|")
    for g in ("lca_5L", "lca_9L"):
        rows = collect_group(wd, g)
        if not rows:
            continue
        base = next((r for r in rows if r["run"] in ("r05", "r050")), None)
        for r in sorted(rows, key=lambda x: x["run"]):
            np_ = r.get("n_params")
            if not np_:
                continue
            ratio = (np_ / base["n_params"]) if base and base.get("n_params") else None
            w("| %s | %s | %s | - | %s |" % (
                g, r["run"], f"{np_:,}",
                ("%.4f" % ratio) if ratio else "-"))
    w()

    # ---------- 5. 未完成的 ----------
    w("## 4. 未完成 / 失败项（如实标注）")
    w()
    bad = [r for r in all_rows if not is_complete(r)]
    if bad:
        w("| 组 | run | 原因 |")
        w("|---|---|---|")
        for r in bad:
            reason = "报错" if r.get("has_traceback") else \
                     ("已跑 %s 轮未完成" % (r.get("epochs_end_lines") or 0))
            w("| %s | %s | %s |" % (r["group"], r["run"], reason))
    else:
        w("（无）")
    w()

    text = "\n".join(lines)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        print("\n已写入: %s" % args.out)


if __name__ == "__main__":
    main()
