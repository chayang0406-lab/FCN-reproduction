"""核验 paper/main.tex 内部的算术一致性。

检查三类关系：
1. 表格中「Δ」列是否等于两列之差
2. 正文引用的差值与表格是否一致
3. 参数量与闭式公式是否吻合
"""
import re
from pathlib import Path

tex = Path("paper/main.tex").read_text(encoding="utf-8", errors="replace")
issues = []


def num(s):
    s = s.strip().replace(",", "").replace("\\,", "")
    s = re.sub(r'\$?([-−])?([\d.]+)\\times10\^\{([-−]?\d+)\}\$?', lambda m:
               ("-" if m.group(1) else "") + str(float(m.group(2)) * 10 ** int(m.group(3))), s)
    s = s.replace("−", "-")
    try:
        return float(s)
    except ValueError:
        return None


print("=" * 70)
print("检查 1：压缩率四档表（表 5-5）的 Δ 列")
print("=" * 70)
# 表 5-5：压缩率 总参数 参数量变化 验证AUC 测试AUC Δ验证AUC Δ测试AUC 显存 预留
base_va, base_ta = 0.815598, 0.816158
rows = [
    ("0.25", 15_556_002, 0.815247, 0.815720, -0.000351, -0.000438, 858.91),
    ("0.50", 16_532_562, 0.815598, 0.816158, None, None, 920.00),
    ("0.75", 17_509_122, 0.815407, 0.815888, -0.000191, -0.000270, 1006.09),
    ("1.00", 18_473_202, 0.815783, 0.816326, 0.000184, 0.000167, 843.73),
]
for r, p, va, ta, dva, dta, mem in rows:
    if dva is not None:
        calc_va = round(va - base_va, 6)
        calc_ta = round(ta - base_ta, 6)
        ok_v = abs(calc_va - dva) < 5e-7
        ok_t = abs(calc_ta - dta) < 5e-7
        status = "OK" if (ok_v and ok_t) else "MISMATCH"
        print(f"  r={r}: Δ验证 表{dva:+.6f} 算{calc_va:+.6f} {'✓' if ok_v else '✗'}"
              f" | Δ测试 表{dta:+.6f} 算{calc_ta:+.6f} {'✓' if ok_t else '✗'}")
        if status == "MISMATCH":
            issues.append(f"表5-5 r={r} Δ列不符")

print()
print("=" * 70)
print("检查 2：参数量变化的百分比")
print("=" * 70)
base_p = 16_532_562
for r, p, pct in [("0.25", 15_556_002, -5.91), ("0.75", 17_509_122, 5.91),
                  ("1.00", 18_473_202, 11.74)]:
    calc = (p - base_p) / base_p * 100
    ok = abs(calc - pct) < 0.006
    print(f"  r={r}: 表 {pct:+.2f}%  算 {calc:+.2f}%  {'✓' if ok else '✗'}")
    if not ok:
        issues.append(f"r={r} 参数变化百分比不符：表{pct} 算{calc:.2f}")

print()
print("=" * 70)
print("检查 3：参数量闭式公式")
print("=" * 70)
def params(V, k, m, L):
    D = m * k
    per_layer = D * (D // 2) + D // 2 + D // 2 + D
    return V * k + 2 * (L * per_layer + (D + 1))

cases = [
    ("Criteo 5层", 910_747, 16, 39, 5, 16_532_562),
    ("Criteo 9层", 910_747, 16, 39, 9, 18_100_050),
]
for name, V, k, m, L, expect in cases:
    got = params(V, k, m, L)
    ok = got == expect
    print(f"  {name}: 公式 {got:,}  论文 {expect:,}  {'✓' if ok else '✗ 差 ' + format(got-expect, ',')}")
    if not ok:
        issues.append(f"{name} 参数量不符")

# 嵌入表
emb = 910_747 * 16
print(f"  嵌入表 V×k = {emb:,}  (论文 14,571,952  {'✓' if emb == 14_571_952 else '✗'})")
cross = 16_532_562 - emb
print(f"  交叉网络 = {cross:,}  (论文 1,960,610  {'✓' if cross == 1_960_610 else '✗'})")

print()
print("=" * 70)
print("检查 4：消融表的降幅倍数")
print("=" * 70)
abl = {"丢指数": -0.000614, "丢线性": -0.000157, "丢三路": -0.000595}
for name, d in abl.items():
    ratio = abs(abl["丢指数"] / abl["丢线性"]) if name == "丢指数" else None
print(f"  丢指数/丢线性 = {abl['丢指数']/abl['丢线性']:.2f}  (论文 3.9×)")
print(f"  丢三路/丢线性 = {abl['丢三路']/abl['丢线性']:.2f}  (论文 3.8×)")
for name, expect in [("丢指数", 3.9), ("丢三路", 3.8)]:
    got = abs(abl[name] / abl["丢线性"])
    if abs(got - expect) > 0.06:
        issues.append(f"{name} 倍数不符：算 {got:.2f} 论文 {expect}")

print()
print("=" * 70)
print("检查 5：多种子统计量")
print("=" * 70)
import statistics as st
seeds = [
    (0.815598, 0.436537, 0.816158, 0.436039),
    (0.815789, 0.436352, 0.816274, 0.435906),
    (0.815569, 0.436451, 0.816131, 0.435952),
    (0.815651, 0.436482, 0.816193, 0.435984),
]
va = [s[0] for s in seeds]; ta = [s[2] for s in seeds]
print(f"  验证均值 {st.mean(va):.6f} (论文 0.815652)  {'✓' if abs(st.mean(va)-0.815652)<1e-6 else '✗'}")
print(f"  验证σ    {st.stdev(va):.2e} (论文 9.76e-05) {'✓' if abs(st.stdev(va)-9.76e-5)<1e-7 else '✗'}")
print(f"  测试均值 {st.mean(ta):.6f} (论文 0.816189)  {'✓' if abs(st.mean(ta)-0.816189)<1e-6 else '✗'}")
print(f"  测试σ    {st.stdev(ta):.2e} (论文 6.21e-05) {'✓' if abs(st.stdev(ta)-6.21e-5)<1e-7 else '✗'}")

print()
print("=" * 70)
print(f"结论：{'全部一致' if not issues else '发现问题 ' + str(len(issues))}")
for x in issues:
    print("  ✗", x)
