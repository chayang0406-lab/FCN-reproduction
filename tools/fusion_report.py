"""汇总融合实验的结果：AUC / LogLoss / 参数量 / 训练时间。"""
import json, os, re, sys

runs = sys.argv[1:]
print("%-22s %-10s %-10s %-10s %-12s" % ("实验", "TEST AUC", "LogLoss", "参数量", "训练耗时"))
rows = []
for r in runs:
    log = "logs/%s.log" % r
    if not os.path.exists(log): 
        print("%-22s %s" % (r, "(无日志)")); continue
    txt = open(log, errors="ignore").read().replace("\r", "\n")
    m = re.findall(r'^TEST\s+(\{.*\})', txt, re.M)
    p = re.findall(r'PARAMS (\d+)', txt)
    t = re.findall(r'^Train (\d+) batches', txt, re.M)
    if not m:
        print("%-22s %s" % (r, "(未完成)")); continue
    d = json.loads(m[-1])
    rows.append((r, d.get("AUC"), d.get("logloss"), p[-1] if p else "?", t[-1] if t else "?"))
for r in rows:
    print("%-22s %-10.6f %-10.6f %-10s %-12s" % (r[0], r[1], r[2], r[3], r[4]))
base = [x for x in rows if x[0].endswith("_avg")]
if base and len(rows) > 1:
    b = base[0]
    print("\n相对 avg 基线：")
    for r in rows:
        if r[0] == b[0]: continue
        print("  %-20s ΔAUC %+.6f  ΔLogLoss %+.6f" % (r[0], r[1]-b[1], r[2]-b[2]))
