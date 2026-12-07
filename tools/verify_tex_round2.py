"""第二轮核验：所有含 Δ 列的表格 + 正文引用一致性。"""
import re
from decimal import Decimal as D
from pathlib import Path

tex = Path("paper/main.tex").read_text(encoding="utf-8", errors="replace")
issues = []

print("=" * 72)
print("A. 组件消融表（表 5-7）Δ 列")
print("=" * 72)
base_v, base_t = D("0.815598"), D("0.816158")
abl = [
    ("线性交互配置", D("0.814984"), D("0.815468"), D("-0.000614"), D("-0.000690")),
    ("指数交互配置", D("0.815441"), D("0.815926"), D("-0.000157"), D("-0.000232")),
    ("普通 BCE",     D("0.815003"), D("0.815461"), D("-0.000595"), D("-0.000697")),
]
for name, va, ta, dva, dta in abl:
    cv = va - base_v
    ct = ta - base_t
    okv = cv == dva
    okt = ct == dta
    print(f"  {name}: Δ验证 算{cv:+} 表{dva:+} {'✓' if okv else '✗'} | "
          f"Δ测试 算{ct:+} 表{dta:+} {'✓' if okt else '✗'}")
    if not okv: issues.append(f"{name} Δ验证 {cv} vs {dva}")
    if not okt: issues.append(f"{name} Δ测试 {ct} vs {dta}")

print()
print("=" * 72)
print("B. BSW-Tri 配对表（表 5-8）")
print("=" * 72)
pairs = [
    ("验证 AUC",     D("0.815598"), D("0.815747"), D("+0.000149")),
    ("验证 LogLoss", D("0.436537"), D("0.436321"), D("-0.000217")),
    ("测试 AUC",     D("0.816158"), D("0.816226"), D("+0.000067")),
    ("测试 LogLoss", D("0.436039"), D("0.435890"), D("-0.000149")),
]
for name, hard, bsw, doc in pairs:
    calc = bsw - hard
    ok = calc == doc
    print(f"  {name}: 算 {calc:+} 表 {doc:+}  {'✓' if ok else '✗'}")
    if not ok: issues.append(f"BSW {name} Δ {calc} vs {doc}")

print()
print("=" * 72)
print("C. 正文引用的差值与表格是否一致")
print("=" * 72)
checks = [
    # (正文说法, 正则, 期望值)
    ("正文说 0.25 档测试 AUC 下降 0.000438", r"测试 AUC 下降 \$?0\.000438", True),
    ("正文说 1.00 档显存下降 76.27 MiB", r"76\.27\s*MiB", True),
    ("正文说参数减少 5.91%", r"5\.91\\%", True),
    ("正文说显存减少 61.09 MiB", r"61\.09\s*MiB", True),
]
for desc, pat, expect in checks:
    found = bool(re.search(pat, tex))
    print(f"  {desc}: {'✓ 找到' if found == expect else '✗ 未找到'}")
    if found != expect:
        issues.append(desc)

print()
print("=" * 72)
print("D. 跨层数对照的百分比")
print("=" * 72)
c5, c9 = 15_556_002, 16_342_242
m5, m9 = 858.91, 1267.93
t5, t9 = 258.5, 313.5
pv = (c9 - c5) / c5 * 100
pm = (m9 - m5) / m5 * 100
pt = (t9 - t5) / t5 * 100
for name, calc, doc in [("参数", pv, 5.05), ("显存", pm, 47.62), ("耗时", pt, 21.28)]:
    ok = abs(calc - doc) < 0.006
    print(f"  {name}: 算 {calc:.2f}%  论文 {doc}%  {'✓' if ok else '✗'}")
    if not ok: issues.append(f"跨层数 {name} {calc:.2f} vs {doc}")

print()
print("=" * 72)
print("E. 显存差值的绝对值")
print("=" * 72)
mem = {0.25: 858.91, 0.50: 920.00, 0.75: 1006.09, 1.00: 843.73}
for r, doc in [(0.25, -61.09), (0.75, 86.09), (1.00, -76.27)]:
    calc = mem[r] - mem[0.50]
    ok = abs(calc - doc) < 0.006
    print(f"  r={r}: 算 {calc:+.2f} MiB  论文 {doc:+.2f}  {'✓' if ok else '✗'}")
    if not ok: issues.append(f"r={r} 显存差 {calc:.2f} vs {doc}")

print()
print("=" * 72)
print(f"结论：{'全部通过' if not issues else f'{len(issues)} 处待核'}")
for x in issues:
    print("  ✗", x)
