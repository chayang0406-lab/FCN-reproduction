import h5py, numpy as np, sys, os
base = sys.argv[1]
def load(n):
    with h5py.File(os.path.join(base, n + ".h5"), "r") as f:
        return {k: f[k][:] for k in list(f.keys())}
va, te = load("valid"), load("test")
keys = list(va.keys())
same_shape = all(va[k].shape == te[k].shape for k in keys)
print("形状一致:", same_shape, "| valid n=%d test n=%d" % (len(va[keys[0]]), len(te[keys[0]])))
all_same = True
for k in keys:
    eq = np.array_equal(va[k], te[k])
    if not eq: all_same = False; print("  字段 %s 不同" % k)
print("valid 与 test 逐元素完全相同:", all_same)
