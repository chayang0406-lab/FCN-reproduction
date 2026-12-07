"""ML-1M 数据审计：year 解析、genre 分词、标签定义。"""
import collections, os, re

RAW = "/tmp/ml1m2/ml-1m"
years, genres_per_movie, bad_year = collections.Counter(), collections.Counter(), []
for line in open(os.path.join(RAW, "movies.dat"), encoding="latin-1"):
    parts = line.rstrip("\n").split("::")
    if len(parts) != 3: continue
    title, g = parts[1], parts[2]
    m = re.search(r"\((\d{4})\)\s*$", title)
    y = m.group(1) if m else "0"
    years[y] += 1
    if not m: bad_year.append(title)
    genres_per_movie[len(g.split("|"))] += 1

print("year 解析：共 %d 部电影，年份取值 %d 个" % (sum(years.values()), len(years)))
print("  最早/最晚：", min(k for k in years if k != "0"), max(years))
print("  解析失败（无括号年份）:", len(bad_year), bad_year[:3])
print("每部电影类型数分布:", sorted(genres_per_movie.items()))

ratings = collections.Counter(); tot = 0
for line in open(os.path.join(RAW, "ratings.dat"), encoding="latin-1"):
    r = line.rstrip("\n").split("::")[2]; ratings[int(r)] += 1; tot += 1
print("\n评分分布:", dict(sorted(ratings.items())))
for thr in (3, 4, 5):
    pos = sum(v for k, v in ratings.items() if k >= thr)
    print("  label = rating>=%d → 正例率 %.2f%%" % (thr, pos/tot*100))
