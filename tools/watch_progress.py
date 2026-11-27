#!/usr/bin/env python3
"""实验进度监控（在远端跑，本地只需一次 SSH）。

用法（远端）：
    python3 tools/watch_progress.py --workdir . --once
    python3 tools/watch_progress.py --workdir . --interval 300

输出：所有实验目录的 epoch 数、参数量、最新 AUC、是否有 result.json。
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time


def scan_run(run_dir):
    """扫一个 run 目录，返回进度摘要。"""
    info = {"dir": run_dir, "name": os.path.basename(run_dir.rstrip("/"))}

    rj = os.path.join(run_dir, "result.json")
    if os.path.exists(rj):
        try:
            d = json.load(open(rj, encoding="utf-8"))
            info.update({
                "done": True,
                "n_params": d.get("n_params"),
                "valid_auc": d.get("valid_auc"),
                "test_auc": d.get("test_auc"),
                "epochs": d.get("early_stop_epoch") or d.get("epochs_end_lines"),
                "sec_per_epoch": d.get("mean_epoch_seconds"),
            })
            return info
        except Exception:
            pass

    log = os.path.join(run_dir, "train.log")
    if not os.path.exists(log):
        info["done"] = False
        info["note"] = "无日志"
        return info

    try:
        txt = open(log, encoding="utf-8", errors="replace").read()
    except Exception as e:
        info["done"] = False
        info["note"] = "读日志失败: %s" % e
        return info

    info["done"] = False
    info["epochs"] = len(re.findall(r"Epoch=\d+ end", txt))

    m = re.search(r"Total number of parameters:\s*(\d+)", txt)
    info["n_params"] = int(m.group(1)) if m else None

    aucs = [float(x) for x in re.findall(r"\[Metrics\] AUC: ([\d.]+) - logloss", txt)]
    info["last_auc"] = aucs[-1] if aucs else None
    info["n_auc"] = len(aucs)

    # 最新 batch 进度
    its = re.findall(r"(\d+)/(\d+) \[[^\]]*?([\d.]+)it/s\]", txt)
    if its:
        info["batch"] = "%s/%s" % (its[-1][0], its[-1][1])
        info["it_per_sec"] = float(its[-1][2])

    # 报错？
    if "Traceback" in txt:
        info["error"] = True
        tail = txt.strip().split("\n")[-6:]
        info["error_tail"] = " | ".join(x.strip() for x in tail)[-200:]

    return info


def collect(workdir):
    """收集所有实验目录。"""
    runs_root = os.path.join(workdir, "runs")
    out = []
    if not os.path.isdir(runs_root):
        return out
    for group in sorted(os.listdir(runs_root)):
        gpath = os.path.join(runs_root, group)
        if not os.path.isdir(gpath):
            continue
        # 两种情况：group 本身就是一个 run，或 group 下还有子 run
        # 排除归档目录（_dead_ 前缀 = 已确认失败/中断，不参与统计）
        subdirs = [d for d in os.listdir(gpath)
                   if os.path.isdir(os.path.join(gpath, d))
                   and not d.startswith("_dead")]
        if "train.log" in os.listdir(gpath) or "result.json" in os.listdir(gpath):
            out.append(scan_run(gpath))
        else:
            for sd in sorted(subdirs):
                out.append(scan_run(os.path.join(gpath, sd)))
    return out


def render(items):
    print("=" * 96)
    print("%-28s %-8s %-12s %-10s %-10s %-8s %s"
          % ("实验", "轮数", "参数量", "最新AUC", "valid", "耗时", "状态"))
    print("=" * 96)
    for x in items:
        name = x["name"]
        ep = x.get("epochs")
        np_ = x.get("n_params")
        la = x.get("last_auc")
        va = x.get("valid_auc")
        sp = x.get("sec_per_epoch")

        status = "✅完成" if x.get("done") else "⏳"
        if x.get("error"):
            status = "❌报错"

        print("%-28s %-8s %-12s %-10s %-10s %-8s %s"
              % (name,
                 ep if ep is not None else "-",
                 f"{np_:,}" if np_ else "-",
                 ("%.6f" % la) if la else "-",
                 ("%.6f" % va) if va else "-",
                 ("%.0fs" % sp) if sp else "-",
                 status))
        if x.get("error"):
            print("     └─ %s" % x.get("error_tail", "")[:160])
        if x.get("batch"):
            print("     └─ batch %s @ %.1f it/s" % (x["batch"], x.get("it_per_sec", 0)))
    print("=" * 96)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--interval", type=int, default=300)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()

    while True:
        print("\n[%s]" % time.strftime("%Y-%m-%d %H:%M:%S"))
        items = collect(os.path.abspath(args.workdir))
        if not items:
            print("（没有实验目录）")
        else:
            render(items)
        if args.once:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
