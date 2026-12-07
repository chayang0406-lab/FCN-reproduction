"""模型剖析：参数分解、推理延迟、显存占用。"""
import argparse, os, sys, time
import numpy as np, torch
from fuxictr.utils import load_config
from fuxictr.features import FeatureMap
from fuxictr.pytorch.dataloaders import H5DataLoader

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True); ap.add_argument("--expid", required=True)
ap.add_argument("--repo", required=True); ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--batches", type=int, default=20)
a = ap.parse_args()
sys.path.insert(0, a.repo)
import src as model_zoo
params = load_config(a.config, a.expid); params["gpu"] = a.gpu
d = os.path.join(params["data_root"], params["dataset_id"])
fm = FeatureMap(params["dataset_id"], d); fm.load(os.path.join(d, "feature_map.json"), params)
model = getattr(model_zoo, params["model"])(fm, **params)
model.load_weights(os.path.join(params["model_root"], params["dataset_id"], a.expid + ".model"))
model.eval()

total = sum(p.numel() for p in model.parameters())
print("总参数量: %d (%.2f M)" % (total, total/1e6))
buckets = {"embedding": 0, "ECN": 0, "LCN": 0, "other": 0}
for name, p in model.named_parameters():
    n = p.numel()
    if name.startswith("embedding_layer"): buckets["embedding"] += n
    elif ".ECN." in name or name.startswith("ECN"): buckets["ECN"] += n
    elif ".LCN." in name or name.startswith("LCN"): buckets["LCN"] += n
    else: buckets["other"] += n
for k, v in buckets.items():
    print("  %-10s %10d (%.1f%%)" % (k, v, v/total*100))

gen = H5DataLoader(fm, stage="test", **params).make_iterator()
batches = []
for i, b in enumerate(gen):
    batches.append(b)
    if i + 1 >= a.batches: break

torch.cuda.reset_peak_memory_stats()
model.testing = True
with torch.no_grad():
    for b in batches[:3]: model.forward(b)
torch.cuda.synchronize()
t0 = time.time()
with torch.no_grad():
    for b in batches: model.forward(b)
torch.cuda.synchronize()
dt = (time.time() - t0) / len(batches)
bs = batches[0].shape[0]
peak = torch.cuda.max_memory_allocated() / 1e6
print("推理: 每批 %d 条耗时 %.2f ms (%.0f 条/秒)" % (bs, dt*1000, bs/dt))
print("推理峰值显存: %.1f MB" % peak)
