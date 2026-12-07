"""全量扫描：找出所有可能的 数值-A / 数值-B / 差值 三元组并核验。"""
import re
from decimal import Decimal as D
from pathlib import Path

tex = Path("paper/main.tex").read_text(encoding="utf-8", errors="replace")
issues = []

print("=" * 72)
print("扫描所有表格行：三列及以上，末列或指定列为差值")
print("=" * 72)

# 通用扫描：行内所有 6 位小数，检查是否存在 a, b, b-a 的关系
found = 0
for ln_no, line in enumerate(tex.split("\n"), 1):
    if not re.match(r'^\s*[\w.$\\{},%\-−+ ]+&', line):
        continue
    cells = [c.strip() for c in line.rstrip("\\ ").split("&")]
    vals = []
    for c in cells:
        c2 = c.replace("−", "-").replace("$", "").strip()
        if re.fullmatch(r'[+-]?0\.\d{4,6}', c2):
            vals.append(D(c2))
    if len(vals) >= 3:
        # 尝试找 a + d = b 的排列
        hit = False
        for i in range(len(vals)):
            for j in range(len(vals)):
                for k in range(len(vals)):
                    if i == j or j == k or i == k:
                        continue
                    if vals[i] + vals[k] == vals[j] and abs(vals[k]) < D("0.01"):
                        print(f"  L{ln_no}: {vals[i]} + {vals[k]} = {vals[j]}  ✓")
                        hit = True
                        break
                if hit: break
            if hit: break
        if not hit and len(vals) == 3:
            # 三列但无闭合关系，可能是 a/基准/差值
            print(f"  L{ln_no}: {vals} —— 未找到闭合关系，需人工判断")
            found += 1

print()
print("=" * 72)
print("专项：含「基准」的行不参与（基准无差值关系）")
print("=" * 72)

# 重新核对所有已知表格
TABLES = {
    "表5-5 压缩率四档": {
        "base": (D("0.815598"), D("0.816158")),
        "rows": [
            ("0.25", D("0.815247"), D("0.815720"), D("-0.000351"), D("-0.000438")),
            ("0.75", D("0.815407"), D("0.815888"), D("-0.000191"), D("-0.000270")),
            ("1.00", D("0.815783"), D("0.816326"), D("0.000185"), D("0.000168")),
        ],
    },
    "表5-9 组件消融": {
        "base": (D("0.815598"), D("0.816158")),
        "rows": [
            ("线性交互", D("0.814984"), D("0.815468"), D("-0.000614"), D("-0.000690")),
            ("指数交互", D("0.815441"), D("0.815926"), D("-0.000157"), D("-0.000232")),
            ("普通BCE", D("0.815003"), D("0.815461"), D("-0.000595"), D("-0.000697")),
        ],
    },
}
for name, spec in TABLES.items():
    bv, bt = spec["base"]
    print(f"\n{name}:")
    for tag, va, ta, dva, dta in spec["rows"]:
        cv, ct = va - bv, ta - bt
        okv, okt = cv == dva, ct == dta
        print(f"  {tag}: Δ验证 {cv:+} vs {dva:+} {'✓' if okv else '✗'} | "
              f"Δ测试 {ct:+} vs {dta:+} {'✓' if okt else '✗'}")
        if not okv: issues.append(f"{name} {tag} Δ验证")
        if not okt: issues.append(f"{name} {tag} Δ测试")

# BSW 表
print("\n表5-8 BSW-Tri 配对:")
bsw = [
    ("验证AUC", D("0.815598"), D("0.815747"), D("0.000149")),
    ("验证LL", D("0.436537"), D("0.436321"), D("-0.000216")),
    ("测试AUC", D("0.816158"), D("0.816226"), D("0.000068")),
    ("测试LL", D("0.436039"), D("0.435890"), D("-0.000149")),
]
for tag, hard, b2, doc in bsw:
    calc = b2 - hard
    ok = calc == doc
    print(f"  {tag}: {calc:+} vs {doc:+}  {'✓' if ok else '✗'}")
    if not ok: issues.append(f"表5-8 {tag}")

print()
print("=" * 72)
print(f"结论：{'全部闭合' if not issues else str(len(issues)) + ' 处不闭合'}")
for x in issues:
    print("  ✗", x)
