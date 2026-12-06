# 第六章实验原始输出

本目录保存论文第 6 章「面向真实场景的评估与改进」的**原始运行产物**，用于复核论文中的每一个数字。

```
experiments/
├── logs.tar.gz      199 个训练/评估日志（训练环境：Linux 服务器 /opt/conda/envs/fcn_cy）
├── results.tar.gz   133 个评估结果 JSON
└── README.md        本文件（含全部复现命令）
```

解压：

```bash
tar xzf logs.tar.gz
tar xzf results.tar.gz
```

---

## 环境与数据说明

| 项目 | 说明 |
|---|---|
| 训练环境 | Linux 服务器，Conda 环境 `fcn_cy`，单卡 RTX 4090 |
| 数据集 | iPinYou（`data/ipinyou_x1_h5`）、ML-1M（`/tmp/ml1m_*`，由 `tools/build_ml1m*.py` 生成） |
| 模型权重 | **未入库**（4.2 GB），位于服务器 `checkpoints/<dataset_id>/*.model` |
| 路径约定 | 下文 `$P` 指服务器项目根 `~/My_project/fcn_cy` |

---

## 6.2 流量分配

```bash
python tools/alloc_eval.py --config code/configs_h5_author \
    --expid ipinyou_fcnv1 --repo code/FCN_repo
```
产物：`results/alloc_ipinyou_fcnv1.json`

---

## 6.3 上游特征缺失的鲁棒性

```bash
python tools/missing_feat.py --config code/configs_h5_author \
    --expid ipinyou_fcnv1 --repo code/FCN_repo
```
产物：`results/missfeat_ipinyou_fcnv1.json`

---

## 6.4 重训周期（历史窗口）

**数据构建**（当前服务器已无 `/tmp` 数据，需先解压 `data/raw/ml-1m.zip`）：

```bash
python tools/build_ml1m_decay.py --raw <ml-1m目录> --csv-dir /tmp/ml1m_u80_csv \
    --out /tmp/ml1m_u80 --decay 0 --dataset-id ml1m_u80
python tools/build_ml1m_decay.py ... --decay 1.0      --dataset-id ml1m_d10
python tools/build_ml1m_decay.py ... --decay 3.0      --dataset-id ml1m_d30
python tools/build_ml1m_decay.py ... --decay 0.000001 --dataset-id ml1m_boot
```

**训练**（四条相同，换 expid）：

```bash
python tools/run_expid_fixed.py --config code/configs_h5_drift \
    --expid ml1m_u80 --gpu 0 --repo code/FCN_repo
```

产物日志：`logs/ml1m_u80.log`、`ml1m_d10.log`、`ml1m_d30.log`、`ml1m_boot.log`

> 论文表 `tab:time-decay` 的四行 = `u80 / d10 / d30 / boot`。

---

## 6.5 在线 A/B 的样本量需求

```bash
python tools/ab_power.py --config code/configs_h5_author \
    --expid ipinyou_fcnv1 --repo code/FCN_repo --repeats 20
python tools/ab_power.py --config code/configs_h5_ml1m \
    --expid ml1m_fcnv1 --repo code/FCN_repo --sizes 5000,20000,50000,100000 --repeats 20
```
产物：`results/abpower_ipinyou_fcnv1.json`、`abpower_ml1m_fcnv1.json`

---

## 6.6 训练时字段丢弃

**训练**（p=0 / 0.1 / 0.2 / 课程式）：

```bash
python tools/run_expid_fixed.py --config code/configs_h5_fdrop \
    --expid ipy_fd_p10c_s2024 --gpu 0 --repo code/FCN_repo
```

| expid 组 | 含义 |
|---|---|
| `ipy_fd_p00_s20xx` | p=0（基线） |
| `ipy_fd_p10_s20xx` | p=0.1 恒定 |
| `ipy_fd_p20_s20xx` | p=0.2 恒定 |
| `ipy_fd_p10c_s20xx` | p=0.1 + 前 45000 步后关闭（推荐） |

**整列缺失鲁棒性**：

```bash
python tools/robust_compare.py --config code/configs_h5_fdrop --repo code/FCN_repo \
    --expids ipy_fd_p10c_s2024,ipy_fd_p10c_s2025,ipy_fd_p10c_s2026,ipy_fd_p10c_s2027,ipy_fd_p10c_s2028 \
    --fields slotid,useragent --max-test 0
```

**单条缺失**：

```bash
python tools/sample_missing.py --config code/configs_h5_fdrop --repo code/FCN_repo \
    --expids ipy_fd_p00_s2024,ipy_fd_p10c_s2024,ipy_fd_p10c_s2025 --max-test 800000
```

**与删 IP 的组合**（数据 `/tmp/ipy/ipinyou_noip`，由 `tools/h5conv_drop.py --drop-field IP` 生成）：

```bash
python tools/run_expid_fixed.py --config code/configs_h5_combo \
    --expid combo_s2024 --gpu 0 --repo code/FCN_repo
```

> ⚠️ `combo_s2026` **未完成**（0 条 TEST，第 29 epoch 手动终止），论文中组合实验按 2 种子报告。

---

## 6.7 兴趣漂移（时间衰减）

**重采样实现**：同 6.4 的 `ml1m_u80 / d10 / d30 / boot` 四组。

**保留全量、额外重复近期样本**：

```bash
python tools/build_ml1m_dup.py --raw <ml-1m目录> --csv-dir /tmp/ml1m_dupU_csv \
    --out /tmp/ml1m_dupU --extra 200000 --recent-frac 0 --dataset-id ml1m_dupU
python tools/build_ml1m_dup.py ... --recent-frac 0.25 --dataset-id ml1m_dupR

python tools/run_expid_fixed.py --config code/configs_h5_dup \
    --expid dup_dupU_s2025 --gpu 0 --repo code/FCN_repo
```

产物日志：`logs/ml1m_dupU*.log`、`ml1m_dupR*.log`

---

## 6.8 冷启动

**测量**：

```bash
python tools/coldstart_eval.py --config code/configs_h5_author \
    --expid ipinyou_fcnv1 --repo code/FCN_repo --max-test 0
```

**哈希分桶**（注意：**未指定 `--fields`，默认对所有字段做哈希**）：

```bash
python tools/hash_rare.py --src /tmp/ipy_raw --dst /tmp/ipy_hash \
    --min-count 5 --buckets 256
python tools/h5conv.py --dataset ipinyou --csv-dir /tmp/ipy_hash \
    --out /tmp/ipy_hash_out --dataset-id ipy_hash
python tools/run_expid_fixed.py --config code/configs_h5_hash \
    --expid ipy_hash_fcnv1 --gpu 0 --repo code/FCN_repo
python tools/coldstart_hash.py --config code/configs_h5_hash \
    --expid ipy_hash_fcnv1 --repo code/FCN_repo --field slotid
```

---

## 6.9 决策层：校准何时带来收益

```bash
python tools/decision_boot.py --config code/configs_h5_author \
    --expid ipinyou_fcnv1 --repo code/FCN_repo --ratios 150,180,220,250,300 --boot 150
python tools/decision_boot.py ... --ratios 100,200,500 --boot 200
```

产物：`results/profit_ipinyou_fcnv1.json`（期望收益口径）、`results/decision_cmp.json`

---

## 6.10 分群评估

```bash
python tools/segment_eval.py --config code/configs_h5_author \
    --expid ipinyou_fcnv1 --repo code/FCN_repo
```
产物：`results/segments_ipinyou_fcnv1.json`

**分群建模对照**（弱项分段单独训练）：

```bash
python tools/build_segment.py --src /tmp/ipy_raw --dst /tmp/ipy_seg \
    --values 705409,705410 --dataset-id ipy_seg
python tools/run_expid_fixed.py --config code/configs_h5_seg \
    --expid ipy_seg_fcnv1 --gpu 0 --repo code/FCN_repo
```

---

## 6.11 重训稳定性

```bash
# 5 种子两两比较（需 configs_h5_stab，把 5 个种子配成独立 expid）
python tools/retrain_stability.py --config code/configs_h5_stab --repo code/FCN_repo \
    --expids ipinyou_fcnv1,ipinyou_seed2025,ipinyou_seed2026,ipinyou_seed2027,ipinyou_seed2028 \
    --max-test 800000 --ks 0.01,0.05,0.10,0.20

# 种子集成
python tools/seed_ensemble.py --config code/configs_h5_stab --repo code/FCN_repo \
    --expids ipinyou_fcnv1,ipinyou_seed2025,ipinyou_seed2026,ipinyou_seed2027,ipinyou_seed2028 \
    --max-test 800000
```
产物：`results/stability.json`

---

## 已知的产物局限

1. **`results/robust_compare.json` 是覆盖写**——只保留了最后一次运行（p=0.1+后段微调，5 种子）。
   p=0.2 与 p=0.1 恒定两组的明细没有独立 JSON，其数字来自当时的终端输出，已记入论文与
   `docs/真实场景改进汇总.md`。需要独立文件可重跑对应 expid 组。
2. **`combo_s2026` 未跑完**（见 6.6 节说明）。
3. **模型权重未入库**，复核需在服务器重新训练或从 `checkpoints/` 取。
4. 部分脚本依赖 `/tmp` 下的中间数据集，服务器重启后会丢失，需按上文命令重建。
