"""第三轮核验：正文与表格的交叉一致性 + 图注数值。"""
import re
from decimal import Decimal as D
from pathlib import Path

tex = Path("paper/main.tex").read_text(encoding="utf-8", errors="replace")
issues = []

print("=" * 72)
print("A. 摘要与正文的数值一致性")
print("=" * 72)
pairs = [
    ("测试 AUC 均值", "0.816189", 3),
    ("与作者日志差 (测试)", r"4\.4\times10\^\{-5\}", 3),
    ("参数减少百分比", r"5\.91\\%", 3),
    ("显存减少 MiB", r"61\.09", 3),
    ("测试 AUC 下降", "0.000438", 3),
    ("BSW 测试 AUC 提升", r"6\.8\times10\^\{-5\}", 3),
]
for name, pat, mincnt in pairs:
    n = len(re.findall(pat, tex))
    ok = n >= mincnt
    print(f"  {name}: 出现 {n} 次  {'✓' if ok else '⚠ 少于预期'}")
    if not ok:
        issues.append(f"{name} 只出现 {n} 次")

print()
print("=" * 72)
print("B. 表 5-2（各数据集复现）内部一致性")
print("=" * 72)
rows = [
    ("Criteo", "0.8163", "0.816189", "-0.0001"),
    ("Avazu", "0.7972", "0.797100", "-0.0001"),
    ("iPinYou", "0.7852", "0.782868", "-0.0023"),
    ("KKBox", "0.8574", "0.857264", "-0.0001"),
    ("ML-1M", "0.9067", "0.811975", "-0.0947"),
]
for name, paper, ours, doc in rows:
    calc = D(ours) - D(paper)
    ok = abs(calc - D(doc)) <= D("0.00005")
    print(f"  {name}: {ours} - {paper} = {calc:+.4f}  表 {doc}  {'✓' if ok else '✗'}")
    if not ok:
        issues.append(f"{name} 差 {calc} vs {doc}")

print()
print("=" * 72)
print("C. 9 层 vs 5 层对照（r=0.25）")
print("=" * 72)
c5, c9 = D("15556002"), D("16342242")
print(f"  参数差 {c9-c5:,}  (论文 786,240  {'✓' if c9-c5 == 786240 else '✗'})")
pv = (c9 - c5) / c5 * 100
print(f"  参数 % {pv:.2f}%  (论文 5.05%  {'✓' if abs(pv - D('5.05')) < D('0.01') else '✗'})")
m5, m9 = D("858.91"), D("1267.93")
print(f"  显存差 {m9-m5}  (论文 409.02  {'✓' if abs((m9-m5) - D('409.02')) < D('0.01') else '✗'})")
pm = (m9 - m5) / m5 * 100
print(f"  显存 % {pm:.2f}%  (论文 47.62%  {'✓' if abs(pm - D('47.62')) < D('0.02') else '✗'})")
t5, t9 = D("258.5"), D("313.5")
pt = (t9 - t5) / t5 * 100
print(f"  耗时 % {pt:.2f}%  (论文 21.28%  {'✓' if abs(pt - D('21.28')) < D('0.02') else '✗'})")

print()
print("=" * 72)
print("D. r=0.50 档的 9 层 vs 5 层")
print("=" * 72)
c5b, c9b = D("16532562"), D("18100050")
pv2 = (c9b - c5b) / c5b * 100
m5b, m9b = D("920.00"), D("1377.96")
pm2 = (m9b - m5b) / m5b * 100
print(f"  参数 % {pv2:.2f}%  (论文 9.48%  {'✓' if abs(pv2 - D('9.48')) < D('0.02') else '✗'})")
print(f"  显存 % {pm2:.2f}%  (论文 49.78%  {'✓' if abs(pm2 - D('49.78')) < D('0.02') else '✗'})")
if abs(pv2 - D('9.48')) >= D('0.02'):
    issues.append(f"r=0.50 参数% {pv2:.2f} vs 9.48")
if abs(pm2 - D('49.78')) >= D('0.02'):
    issues.append(f"r=0.50 显存% {pm2:.2f} vs 49.78")

print()
print("=" * 72)
print("E. 检查是否还有 Δ 列不闭合的表格行")
print("=" * 72)
# 扫描所有含三列小数的表格行
bad = 0
for m in re.finditer(r'^[^\\&]*&\s*(0\.\d{6})\s*&\s*(0\.\d{6})\s*&\s*([+−-]0\.\d{6})', tex, re.M):
    a, b, d = D(m.group(1)), D(m.group(2)), D(m.group(3).replace("−", "-"))
    calc = b - a
    if calc != d:
        bad += 1
        print(f"  ✗ {m.group(1)} -> {m.group(2)}: 算 {calc:+} 表 {d:+}")
        print(f"     {m.group(0)[:80]}")
if bad == 0:
    print("  所有 Δ 列均闭合")
else:
    issues.append(f"{bad} 处 Δ 列不闭合")

print()
print("=" * 72)
print(f"结论：{'全部通过' if not issues else str(len(issues)) + ' 处待处理'}")
for x in issues:
    print("  ✗", x)
