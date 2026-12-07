"""第四轮：把论文表格里的关键数值与 experiments 归档交叉核对。"""
import json
import re
from pathlib import Path

RES = Path(r"C:\Users\mianshi-huiyi\AppData\Local\Temp\rr2\results")
LOG = Path(r"C:\Users\mianshi-huiyi\AppData\Local\Temp\ll2\logs")
tex = Path("paper/main.tex").read_text(encoding="utf-8", errors="replace")

issues = []
print("=" * 72)
print("A. 校准器样本效率（图 5-6 / 表口径）与 calcurve 归档")
print("=" * 72)
p = RES / "calcurve_kkbox_fcnv1.json"
if p.is_file():
    d = json.loads(p.read_text(encoding="utf-8"))
    sizes = d["sizes"]
    print(f"  归档 sizes: {sizes}")
    # 论文 7.8 节的表格（md 报告），抽查 temp 与 isotonic
    doc_temp = {1000: 1.078, 5000: 1.084, 20000: 0.693,
                100000: 0.726, 300000: 0.693, 700000: 0.692}
    print("  温度缩放（论文 vs 归档）：")
    for s in sizes:
        cell = d["curve"]["temp(1p)"].get(str(s))
        if not cell:
            continue
        arc = cell["ece_mean"] * 100
        doc = doc_temp.get(s)
        ok = doc is not None and abs(arc - doc) < 0.002
        print(f"    {s:>7}: 归档 {arc:.4f}%  论文 {doc}%  {'✓' if ok else '✗'}")
        if not ok:
            issues.append(f"temp {s} {arc:.4f} vs {doc}")
else:
    print("  跳过（文件缺失）")

print()
print("=" * 72)
print("B. 分段校准三组（图 7-x）与归档")
print("=" * 72)
specs = [
    ("gender", "hetero_ml1m_het_fcnv1.json", ["等渗（不知 w）"], ["分段等渗（各段各自校准）"]),
    ("age", "hetage_ml1m_hetage_fcnv1.json", ["等渗（全局，不知 w）"], ["分段等渗（young/old 各自）"]),
    ("city", "kkboxhet_kkbox_het_fcnv1.json", ["等渗（全局）"], ["分段等渗（A/B 各自）"]),
]
doc_vals = {"gender": (0.7424, 0.7711), "age": (0.7370, 0.7661), "city": (0.7365, 0.7648)}
for name, fn, gk, sk in specs:
    fp = RES / fn
    if not fp.is_file():
        print(f"  {name}: 缺 {fn}")
        continue
    d = json.loads(fp.read_text(encoding="utf-8"))
    rows = d.get("rows", d)
    g = next((rows[k]["auc"] for k in gk if k in rows), None)
    s = next((rows[k]["auc"] for k in sk if k in rows), None)
    dg, ds = doc_vals[name]
    okg = g is not None and abs(g - dg) < 0.0001
    oks = s is not None and abs(s - ds) < 0.0001
    print(f"  {name}: 归档 {g:.6f}/{s:.6f}  论文 {dg}/{ds}  "
          f"{'✓' if okg and oks else '✗'}")
    if not (okg and oks):
        issues.append(f"{name} 归档与论文不符")

print()
print("=" * 72)
print("C. 二维扫描比值（图 7-x）与归档")
print("=" * 72)
p = RES / "shift2d_kkbox.json"
if p.is_file():
    d = json.loads(p.read_text(encoding="utf-8"))
    doc = {(5, 0.0): 2.10, (5, 0.25): 1.08, (5, 0.5): 1.29,
           (300, 1.0): 0.29, (100, 1.0): 0.45}
    allok = True
    for (sz, rho), expect in doc.items():
        s = sz * 1000
        cell = d["out"].get(f"{s}_{rho:.2f}", {})
        if cell.get("temp"):
            ratio = cell["iso"] / cell["temp"]
            ok = abs(ratio - expect) < 0.006
            print(f"  {sz}k rho={rho}: 归档 {ratio:.2f}  论文 {expect}  {'✓' if ok else '✗'}")
            if not ok:
                allok = False
                issues.append(f"shift2d {sz}k {rho}")
    if allok:
        print("  抽查全部一致")
else:
    print("  跳过")

print()
print("=" * 72)
print("D. fresh_sweep 五档（图 7-x）与日志")
print("=" * 72)
hits = list(LOG.rglob("fresh_sweep.log"))
if hits:
    text = hits[0].read_text(encoding="utf-8", errors="replace")
    doc = {"0.05": (19.2, 39.8), "0.10": (13.6, 64.8), "0.20": (14.2, 50.5),
           "0.30": (10.9, 46.2), "0.50": (8.5, 61.3)}
    cur = None
    got = {}
    for line in text.splitlines():
        s = line.strip()
        m = re.match(r"---\s*frac=([0-9.]+)\s*---", s)
        if m:
            cur = m.group(1)
            got[cur] = {}
            continue
        m2 = re.match(r"^(温度缩放|等渗)\s+[0-9.]+\s+(-?[0-9.]+)\s*%", s)
        if m2 and cur:
            got[cur]["temp" if m2.group(1) == "温度缩放" else "iso"] = abs(float(m2.group(2)))
    for f, (dt, di) in doc.items():
        g = got.get(f, {})
        ok = abs(g.get("temp", -1) - dt) < 0.06 and abs(g.get("iso", -1) - di) < 0.06
        print(f"  frac={f}: 日志 {g.get('temp')}/{g.get('iso')}  论文 {dt}/{di}  {'✓' if ok else '✗'}")
        if not ok:
            issues.append(f"fresh {f}")
else:
    print("  跳过")

print()
print("=" * 72)
print(f"结论：{'全部通过' if not issues else str(len(issues)) + ' 处不符'}")
for x in issues:
    print("  ✗", x)
