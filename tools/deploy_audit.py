"""部署审计：给定一个已训练模型，输出可执行的部署建议。

一条命令回答四个工程问题：
  1) 参数都花在哪了（嵌入 vs 网络）
  2) 每个字段对精度的贡献（置换重要性）
  3) 每个字段缺失时精度掉多少（上游故障影响）
  4) 哪些字段可以删（节省参数且不影响精度），预计节省多少

输出 Markdown 报告，可直接贴进部署文档。
"""
import argparse, json, os, sys
import numpy as np, torch
from sklearn.metrics import roc_auc_score
from fuxictr.utils import load_config
from fuxictr.features import FeatureMap
from fuxictr.pytorch.dataloaders import H5DataLoader

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True); ap.add_argument("--expid", required=True)
ap.add_argument("--repo", required=True); ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--max-test", type=int, default=200000)
ap.add_argument("--perm-repeats", type=int, default=2)
ap.add_argument("--drop-thr", type=float, default=0.001, help="ΔAUC 低于此值视为可删")
ap.add_argument("--out", default=None)
a = ap.parse_args()
sys.path.insert(0, a.repo)
import src as model_zoo
params = load_config(a.config, a.expid); params["gpu"] = a.gpu
d = os.path.join(params["data_root"], params["dataset_id"])
fm = FeatureMap(params["dataset_id"], d); fm.load(os.path.join(d, "feature_map.json"), params)
model = getattr(model_zoo, params["model"])(fm, **params)
model.load_weights(os.path.join(params["model_root"], params["dataset_id"], a.expid + ".model"))
model.eval(); model.testing = True

# ---------- 1. 参数归因 ----------
total = sum(p.numel() for p in model.parameters())
emb = sum(p.numel() for n, p in model.named_parameters() if n.startswith("embedding_layer"))
net = total - emb

# ---------- 数据 ----------
gen = H5DataLoader(fm, stage="test", **params).make_iterator()
X, Y = [], []
for b in gen:
    Y.append(np.asarray(model.get_labels(b).cpu().numpy()).reshape(-1))
    X.append(np.asarray(b.cpu().numpy()).reshape(len(Y[-1]), -1).astype(np.int64))
X = np.concatenate(X); y = np.concatenate(Y).astype(np.float64)
if a.max_test and len(y) > a.max_test:
    idx = np.random.default_rng(0).choice(len(y), a.max_test, replace=False)
    X, y = X[idx], y[idx]

def predict(Xa):
    outs = []
    with torch.no_grad():
        for i in range(0, len(Xa), 8192):
            bt = torch.from_numpy(Xa[i:i+8192]).to(model.device)
            outs.append(np.asarray(model.forward(bt)["y_pred"].cpu().numpy()).reshape(-1))
    return np.concatenate(outs)

p0 = predict(X); auc0 = roc_auc_score(y, p0)
rng = np.random.default_rng(7)
rows = []
for j, f in enumerate(fm.features.keys()):
    # 置换重要性
    d_perm = []
    for _ in range(a.perm_repeats):
        Xp = X.copy(); Xp[:, j] = rng.permutation(Xp[:, j])
        d_perm.append(auc0 - roc_auc_score(y, predict(Xp)))
    # 缺失影响（置 OOV）
    Xm = X.copy(); Xm[:, j] = 0
    d_miss = auc0 - roc_auc_score(y, predict(Xm))
    rows.append(dict(field=f, d_perm=float(np.mean(d_perm)), d_missing=float(d_miss)))

# 字段嵌入参数
emb_params = {}
for f in fm.features:
    try:
        vs = fm.features[f]["vocab_size"]
    except Exception:
        vs = 0
    emb_params[f] = int(vs) * int(params.get("embedding_dim", 16)) * int(params.get("num_heads", 1))

droppable = [r for r in rows if abs(r["d_perm"]) < a.drop_thr and abs(r["d_missing"]) < a.drop_thr]
must_keep = sorted(rows, key=lambda r: -r["d_missing"])[:3]
save = sum(emb_params.get(r["field"], 0) for r in droppable)

lines = []
lines.append("# 部署审计报告：`%s`" % a.expid)
lines.append("")
lines.append("评估样本 %d 条，完整特征测试 AUC = **%.6f**。" % (len(y), auc0))
lines.append("")
lines.append("## 1. 参数归因")
lines.append("")
lines.append("| 部分 | 参数量 | 占比 |")
lines.append("|---|---|---|")
lines.append("| 嵌入表 | %d | %.1f%% |" % (emb, emb / total * 100))
lines.append("| 网络（ECN+LCN 等） | %d | %.1f%% |" % (net, net / total * 100))
lines.append("| **合计** | **%d** | 100%% |" % total)
lines.append("")
lines.append("## 2. 字段影响（按缺失影响排序）")
lines.append("")
lines.append("| 字段 | 嵌入参数 | 置换 ΔAUC | 缺失 ΔAUC | 判定 |")
lines.append("|---|---|---|---|---|")
for r in sorted(rows, key=lambda r: -r["d_missing"]):
    tag = "可删" if r in droppable else ("**必须保留**" if r in must_keep else "保留")
    lines.append("| `%s` | %d | %+.6f | %+.6f | %s |" % (
        r["field"], emb_params.get(r["field"], 0), r["d_perm"], r["d_missing"], tag))
lines.append("")
lines.append("## 3. 结论与建议")
lines.append("")
lines.append("**必须保留**（缺失影响最大）：%s" % "、".join("`%s`(%.4f)" % (r["field"], r["d_missing"]) for r in must_keep))
lines.append("")
if droppable:
    lines.append("**可删除**（置换与缺失影响均低于 %.3f）：%s" % (
        a.drop_thr, "、".join("`%s`" % r["field"] for r in droppable)))
    lines.append("")
    lines.append("删除上述字段可减少 **%d** 个嵌入参数（占总量 %.1f%%）。" % (save, save / total * 100))
else:
    lines.append("没有字段同时满足「置换与缺失影响都很小」，不建议删字段。")
lines.append("")
text = "\n".join(lines)
out = a.out or ("DEPLOY_AUDIT_%s.md" % a.expid)
open(out, "w", encoding="utf-8").write(text)
print(text)
json.dump({"expid": a.expid, "auc": float(auc0), "total": int(total), "emb": int(emb),
           "rows": rows, "droppable": [r["field"] for r in droppable]},
          open(out.replace(".md", ".json"), "w"), indent=2)
