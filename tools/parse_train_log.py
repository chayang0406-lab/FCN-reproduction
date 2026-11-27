#!/usr/bin/env python3
"""从训练日志解析指标（统一入口，供所有分析脚本复用）。

## 为什么单独抽出来

本项目踩过一个坑：`run_e0_baseline_v2.py` 写的 `result.json` 里
`valid_auc` 全是 `None`，但日志里明明有数据。原因是解析正则与 fuxictr
的实际日志格式不匹配。

**教训**：解析逻辑必须集中一处、且用真实日志验证过，不能每个脚本各写一份。

## fuxictr 2.0.1 的日志格式（实测）

```
2026-11-23 13:31:39,416 P2540 INFO Total number of parameters: 16532562.
2026-11-23 13:31:39,417 P2540 INFO ************ Epoch=1 start ************
...
2026-11-23 13:35:00,000 P2540 INFO [Metrics] AUC: 0.804883 - logloss: 0.446329
2026-11-23 13:35:00,100 P2540 INFO ************ Epoch=1 end ************
...
2026-11-23 14:00:00,000 P2540 INFO ********* Epoch==23 early stop *********
2026-11-23 14:00:10,000 P2540 INFO ****** Validation evaluation ******
2026-11-23 14:00:10,500 P2540 INFO [Metrics] logloss: 0.436537 - AUC: 0.815598
2026-11-23 14:00:20,000 P2540 INFO ******** Test evaluation ********
2026-11-23 14:00:20,500 P2540 INFO [Metrics] logloss: 0.436039 - AUC: 0.816158
```

**三个关键陷阱**：
1. **逐轮 Metrics 是 `AUC: X - logloss: Y`，最终评估是 `logloss: X - AUC: Y`（顺序相反）**
   → 用 `AUC: ... - logloss` 匹配逐轮，用 `logloss: ... - AUC` 匹配最终
2. **`Epoch=1 start` 只打一次**，后续只有 `end`
   → 每轮耗时必须 `end` 差分
3. **tqdm 把时间戳挤到行中间**（`\r` 覆盖）
   → 正则不能加 `^` 锚点

## 用法
    from parse_train_log import parse_log
    info = parse_log("runs/xxx/train.log")
"""
import os
import re
from datetime import datetime


def parse_log(path):
    """解析 fuxictr 训练日志，返回指标字典。

    返回字段：
        n_params            int|None
        epoch_auc           list[float]   逐轮验证集 AUC
        epoch_logloss       list[float]
        valid_auc           float|None    最终（加载 best model 后）
        valid_logloss       float|None
        test_auc            float|None
        test_logloss        float|None
        early_stop_epoch    int|None
        epochs_end_lines    int
        epoch_seconds       list[float]   每轮耗时（end 差分）
        mean_epoch_seconds  float|None
        lr_decay            list[dict]    {epoch, lr}
        last_iters_per_sec  float|None
        has_traceback       bool
        error_tail          str
    """
    if not os.path.exists(path):
        return {"error": "日志不存在: %s" % path}

    txt = open(path, encoding="utf-8", errors="replace").read()
    out = {}

    # --- 参数量 ---
    m = re.search(r"Total number of parameters:\s*(\d+)", txt)
    out["n_params"] = int(m.group(1)) if m else None

    # --- 逐轮 Metrics（AUC 在前，logloss 在后）---
    ep = re.findall(r"\[Metrics\] AUC: ([\d.]+) - logloss: ([\d.]+)", txt)
    out["epoch_auc"] = [float(a) for a, _ in ep]
    out["epoch_logloss"] = [float(l) for _, l in ep]

    # --- 最终评估（logloss 在前，AUC 在后）---
    mv = re.search(
        r"Validation evaluation.*?\[Metrics\] logloss: ([\d.]+) - AUC: ([\d.]+)",
        txt, re.S)
    mt = re.search(
        r"Test evaluation.*?\[Metrics\] logloss: ([\d.]+) - AUC: ([\d.]+)",
        txt, re.S)
    out["valid_logloss"] = float(mv.group(1)) if mv else None
    out["valid_auc"] = float(mv.group(2)) if mv else None
    out["test_logloss"] = float(mt.group(1)) if mt else None
    out["test_auc"] = float(mt.group(2)) if mt else None

    # --- 早停 ---
    m = re.search(r"Epoch==(\d+) early stop", txt)
    out["early_stop_epoch"] = int(m.group(1)) if m else None
    out["epochs_end_lines"] = len(re.findall(r"Epoch=\d+ end", txt))

    # --- 每轮耗时（end 差分；不加 ^ 锚点）---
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

    # --- lr 衰减（用 Evaluation @epoch 归属，不是 end 行）---
    dec = []
    for mm in re.finditer(r"Reduce learning rate on plateau: ([\d.]+)", txt):
        ev = re.findall(r"Evaluation @epoch (\d+)", txt[:mm.start()])
        dec.append({"epoch": int(ev[-1]) if ev else None,
                    "lr": float(mm.group(1))})
    out["lr_decay"] = dec

    # --- 吞吐 ---
    its = re.findall(r"([\d.]+)it/s\]", txt)
    out["last_iters_per_sec"] = float(its[-1]) if its else None

    # --- 报错 ---
    out["has_traceback"] = "Traceback" in txt
    if out["has_traceback"]:
        tail = [x.strip() for x in txt.strip().split("\n")[-8:]]
        out["error_tail"] = " | ".join(tail)[-300:]
    else:
        out["error_tail"] = ""

    return out


def is_complete(info):
    """判断一个 run 是否完整（三项齐备）。"""
    return bool(info.get("valid_auc") and info.get("test_auc")
                and info.get("n_params"))


def summarize(paths, label=""):
    """对多个日志做汇总统计。"""
    import statistics
    rows = []
    for p in paths:
        info = parse_log(p)
        if is_complete(info):
            rows.append((p, info))

    if not rows:
        return {"n": 0, "label": label}

    va = [i["valid_auc"] for _, i in rows]
    ta = [i["test_auc"] for _, i in rows]
    res = {
        "label": label,
        "n": len(rows),
        "valid_mean": statistics.mean(va),
        "valid_sd": statistics.stdev(va) if len(va) > 1 else 0.0,
        "valid_min": min(va),
        "valid_max": max(va),
        "test_mean": statistics.mean(ta),
        "test_sd": statistics.stdev(ta) if len(ta) > 1 else 0.0,
        "rows": rows,
    }
    # 8 种子配对设计的分辨率
    if res["valid_sd"] > 0:
        k = 1.959964 + 0.841621
        res["delta_min_8"] = k * res["valid_sd"] / (8 ** 0.5)
        res["delta_min_n"] = k * res["valid_sd"] / (max(2, len(rows)) ** 0.5)
    return res


if __name__ == "__main__":
    import sys
    import json
    if len(sys.argv) < 2:
        print("用法: python3 parse_train_log.py <log1> [log2 ...]")
        sys.exit(2)
    for p in sys.argv[1:]:
        info = parse_log(p)
        print("=" * 70)
        print(p)
        print("=" * 70)
        for k in ("n_params", "valid_auc", "valid_logloss", "test_auc",
                  "test_logloss", "early_stop_epoch", "epochs_end_lines",
                  "mean_epoch_seconds", "lr_decay", "has_traceback"):
            print("  %-20s %s" % (k, info.get(k)))
        if info.get("error_tail"):
            print("  error: %s" % info["error_tail"][:200])
