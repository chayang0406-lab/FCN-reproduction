"""校验 LCA 压缩率实现：r=0.5 应与原 FCNv1 参数一致；各档应满足论文公式。"""
import argparse, os, sys
from fuxictr.utils import load_config
from fuxictr.features import FeatureMap
from fuxictr.pytorch.models import BaseModel

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True); ap.add_argument("--expid", required=True)
ap.add_argument("--repo", required=True); ap.add_argument("--gpu", type=int, default=-1)
a = ap.parse_args()
sys.path.insert(0, a.repo)
import src as model_zoo
params = load_config(a.config, a.expid); params["gpu"] = a.gpu
d = os.path.join(params["data_root"], params["dataset_id"])
fm = FeatureMap(params["dataset_id"], d); fm.load(os.path.join(d, "feature_map.json"), params)
D = fm.sum_emb_out_dim()
print("交叉层输入维度 D =", D)

base = getattr(model_zoo, "FCNv1")(fm, **params)
n_base = sum(p.numel() for p in base.parameters())
print("原始 FCNv1 参数量 =", n_base)

L_e = params.get("exp_num_layers", 3); L_l = params.get("lin_num_layers", 3)
print("%-6s %-8s %-12s %-12s" % ("r", "d", "参数量", "与 r=0.5 之差"))
rows = {}
for r in (0.5, 0.25, 0.75, 1.0):
    p = dict(params); p["lca_ratio"] = r; p.pop("gpu", None)
    m = getattr(model_zoo, "FCNv1LCA")(fm, gpu=a.gpu, **p)
    n = sum(q.numel() for q in m.parameters())
    dd = m.ECN.proj_dim
    rows[r] = n
    print("%-6.2f %-8d %-12d %-12d" % (r, dd, n, n - rows[0.5]))
print()
print("r=0.5 与原始 FCNv1 参数一致:", rows[0.5] == n_base)

def formula(r, L, D):
    if abs(r - 1.0) < 1e-9:
        return L*(D*D + D) + (D + 1)
    dd = D//2 if abs(r-0.5) < 1e-9 else int(round(r*D))
    return L*(D*dd + 2*dd + D) + (D + 1)
print("\n按论文公式核算（不含 BN/γ/β 等附加项，仅作量级对照）：")
for r in (0.5, 0.25, 0.75, 1.0):
    print("  r=%.2f  ECN公式=%d  LCN公式=%d" % (r, formula(r, L_e, D), formula(r, L_l, D)))
