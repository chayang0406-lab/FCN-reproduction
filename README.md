# FCN: 复现与面向部署的改进

本仓库复现 KDD'26 论文 *FCN: Fusing Exponential and Linear Cross Network for Click-Through Rate Prediction*，
并在 iPinYou 与 ML-1M 上考察三种面向部署的改进：字段裁剪、训练期随机遮蔽与事后概率校准。

论文源码位于 [`paper/`](paper/)，编译产物为 [`paper/main.pdf`](paper/main.pdf)。

---

## 目录结构

```
code/
  FCN_repo/      作者原始实现（零改动，作为复现基准）
  configs*/      实验配置，每个目录含 dataset_config.yaml 与 model_config.yaml
  src/           改进实现
tools/           数据转换、训练入口与评估脚本
paper/           LaTeX 论文
report/          实验报告
docs/            过程记录
experiments/     日志与结果归档
data/            数据集（不入库）
```

---

## 环境

```bash
conda create -n fcn_cy python=3.11 -y
conda activate fcn_cy

pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install fuxictr==2.0.1 scikit-learn==1.4.2 numpy==1.25.0
```

`scikit-learn` 需锁定 1.4.2：1.5 起移除 `log_loss` 的 `eps` 参数，训练若干轮后报错退出。

---

## 数据准备

```bash
# 1. 下载 reczoo 发布版
for ds in iPinYou_x1 KKBox_x1 Avazu_x4; do
  curl -sSL -o data/raw/${ds}.zip \
    "https://huggingface.co/datasets/reczoo/${ds}/resolve/main/${ds}.zip"
done

# 2. 转为 HDF5（脚本会输出词表规模与字段数供核对）
python tools/h5conv.py --dataset ipinyou \
  --csv-dir data/iPinYou --out data/ipinyou_x1_h5 --dataset-id ipinyou_x1_h5

# 3. 字段裁剪：删除指定列后重建
python tools/h5conv_drop.py --dataset ipinyou \
  --csv-dir data/iPinYou --out data/ipinyou_noip_h5 \
  --dataset-id ipinyou_noip_h5 --drop-field IP
```

重跑转换前需删除输出目录下的 `feature_map.json`，否则 `build_dataset` 会跳过重建并直接返回。

---

## 复现

```bash
python tools/run_expid_fixed.py \
  --config code/configs_h5_author \
  --expid ipinyou_fcnv1 \
  --gpu 0 --repo code/FCN_repo
```

同一入口用于全部实验，仅切换 `--config` 与 `--expid`。每个实验的完整配置会写入日志首部，模型权重与评价结果按 expid 落盘。

---

## 改进方法

| 方案 | 内容 | 配置 / 入口 |
|---|---|---|
| A | LCA 投影压缩率参数化，`r` 取 0.25 / 0.50 / 0.75 / 1.00 | `code/configs_h5_lca`，如 `ml1m_lca_r050_s2025` |
| B | 辅助损失权重改为有界软权重（BSW-Tri） | `tri_bce_mode` 与 `tri_bce_alpha` / `tri_bce_beta` |
| C | 删除低贡献字段（iPinYou 删 `IP`） | `tools/h5conv_drop.py --drop-field IP`，配置见 `code/configs_h5_noip` |
| D | 训练期随机遮蔽，`p=0.1`、前 40,000 批生效 | 模型 `FCNv1FieldDrop`，配置见 `code/configs_h5_fdrop` |
| E | 事后概率校准（温度缩放 / Beta / 等渗，按验证集 BIC 选择） | `tools/calib_new.py` |

```bash
# 方案 D
python tools/run_expid_fixed.py --config code/configs_h5_fdrop \
  --expid ipy_fd_p01_s2024 --gpu 0 --repo code/FCN_repo

# 方案 E：校准质量评价
python tools/calib_new.py --config <配置目录> --expid <expid> --repo code/FCN_repo
```

---

## 离线评估

| 项目 | 脚本 |
|---|---|
| 字段重要性筛查（置换 / 置未登录项） | `tools/field_perm.py`、`tools/missing_feat.py` |
| 整列缺失鲁棒性对照 | `tools/robust_compare.py` |
| 样本级随机缺失 | `tools/sample_missing.py` |
| 低频值哈希分桶与冷启动 | `tools/hash_rare.py`、`tools/coldstart_eval.py` |
| 时间窗口与时间衰减数据集 | `tools/build_ml1m_decay.py` |
| 分群性能与分群建模 | `tools/segment_eval.py` |
| 跨种子稳定性与集成 | `tools/retrain_stability.py`、`tools/seed_ensemble.py` |
| 离线收益与阈值扫描 | `tools/decision_beta.py` |
| A/B 实验样本量估算 | `tools/ab_power2.py` |

```bash
python tools/robust_compare.py --config <配置目录> --repo code/FCN_repo \
  --expids <expid1>,<expid2> --fields slotid,useragent
```

---

## 论文

```bash
cd paper
xelatex main.tex && biber main && xelatex main.tex && xelatex main.tex
```

插图数据由 `tools/extract_figdata.py` 从 `experiments/` 与 `results/` 导出，输出为 CSV。

---

## 关键配置

各数据集超参不同，不可通用一套配置。

| 数据集 | 批大小 | 嵌入维度 | Dropout | 指数交叉层 | 线性交叉层 | 头数 | 批归一化 |
|---|---|---|---|---|---|---|---|
| Criteo | 8,192 | 16 | 0.1 | 4 | 1 | 1 | 否 |
| Avazu | 10,000 | 16 | 0 | 4 | 4 | 4 | 是 |
| iPinYou | 4,096 | 16 | 0.2 | 4 | 3 | 2 | 是 |
| KKBox | 10,000 | 128 | 0.2 | 4 | 4 | 1 | 是 |
| ML-1M | 4,096 | 16 | 0.2 | 4 | 4 | 1 | 是 |

数据集规模：

| 数据集 | 实例数 | 字段数 | 词表量 |
|---|---|---|---|
| Criteo | 45,840,617 | 39 | 910,747 |
| Avazu | 40,428,967 | 24 | 3,750,999 |
| iPinYou | 19,495,974 | 16 | 650,922 |
| KKBox | 7,377,418 | 13 | 91,756 |
| ML-1M | 1,000,209 | 7 | 10,014 |

iPinYou 原始发布版的验证文件与测试文件逐元素相同，本仓库重新划分为
训练 13,855,733 / 验证 1,539,525 / 测试 4,100,716，全部实验在该划分上重跑。

---

## 注意事项

1. 重跑数据转换前必须删除旧的 `feature_map.json`，否则脚本会静默跳过重建。
2. 训练期间避免并行执行重 IO 任务（解压、统计行数、转换 HDF5），否则单轮耗时会成倍增加。
3. 同一张卡上并行运行多个训练任务会互相影响吞吐，跨实验比较训练时间时需保持并行任务数一致。

---

## 引用

```bibtex
@inproceedings{fcn2026,
  title     = {FCN: Fusing Exponential and Linear Cross Network for Click-Through Rate Prediction},
  booktitle = {Proceedings of the 32nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining},
  year      = {2026},
  doi       = {10.1145/3770854.3780177}
}
```
