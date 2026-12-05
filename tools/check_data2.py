"""数据管线正确性检查：规模、标签率、跨集重叠（泄漏）、高基数分布。"""
import h5py, numpy as np, sys, os

base = sys.argv[1]

def load(name):
    with h5py.File(os.path.join(base, name + ".h5"), "r") as f:
        keys = list(f.keys())
        d = {k: f[k][:] for k in keys}
    return d, keys

tr, keys = load("train")
va, _ = load("valid")
te, _ = load("test")
label = "label" if "label" in keys else "click"
feat_keys = [k for k in keys if k != label]
print("字段数: %d | 标签列: %s" % (len(feat_keys), label))
for name, d in (("train", tr), ("valid", va), ("test", te)):
    lab = d[label]
    print("%-6s n=%-9d 正例率=%.6f" % (name, len(lab), float(np.mean(lab))))

def sig(d):
    cols = [np.asarray(d[k]).reshape(len(d[label]), -1) for k in keys]
    return np.hstack(cols)

tr_set = set(map(bytes, sig(tr)))
ov_v = sum(1 for r in sig(va) if bytes(r) in tr_set)
ov_t = sum(1 for r in sig(te) if bytes(r) in tr_set)
print("valid∩train 完全重叠: %d (%.3f%%)" % (ov_v, ov_v / len(va[label]) * 100))
print("test ∩train 完全重叠: %d (%.3f%%)" % (ov_t, ov_t / len(te[label]) * 100))

print("字段分布（训练集）:")
for k in feat_keys:
    v = np.asarray(tr[k]).reshape(len(tr[label]), -1)[:, 0]
    uniq, cnt = np.unique(v, return_counts=True)
    print("  %-18s 取值数=%-8d 稀有值(<=2次)占比=%.1f%%" % (k, len(uniq), float((cnt <= 2).sum()) / len(uniq) * 100))
