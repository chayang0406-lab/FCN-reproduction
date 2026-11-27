# FCN 复现与环境迭代（海光 DCU 单卡）

复现 **FCN: Fusing Exponential and Linear Cross Network for CTR Prediction**（KDD'26，DOI `10.1145/3770854.3780177`，arXiv `2407.13349v8`），
在现有开源实现基础上做**可移植性/性能优化**，并补齐论文要求的多数据集与基线对比。

> 本文档是项目索引。课程报告见 [`report/课程设计报告.md`](report/课程设计报告.md)。

**仓库**：https://github.com/buzhimingLF/FCN-Fusing-Exponential-and-Linear-Cross-Network-for-Click-Through-Rate-Prediction

---

## 一、当前状态（2026-11-26）

| 项 | 已核验结果与待办 |
|---|---|
| **Criteo 基线** | 4 个种子完成，验证 AUC 均值 **0.815652**（σ 9.76×10⁻⁵）、测试 **0.816189**，参数全部为 **16,532,562**。日志：`runs/e0_baseline/e0_exp4_lin1_seed20{25..28}/train.log`。 |
| **Avazu 基线** | 验证/测试 AUC **0.796968 / 0.797100**，参数 **241,256,770**。星期与周末用行号代理，不视为原始特征复刻。结果：`runs/repro_avazu/avazu_seed2025/result_fixed.json`。 |
| **iPinYou、KKBox** | 数据规模与词表已核验，训练已排队。iPinYou 的作者配置复用验证与测试切分，不能称为独立测试。 |
| **ML-1M 数据** | 官方 CTR 版不可得（HTTP 401），按论文行数标定重建，**739,012 行 / 7 字段**精确对齐。重建口径见报告第 4.2 节。训练已排队。 |
| **LCA 5 层四档** | **全部完成**。参数 15,556,002 / 16,532,562 / 17,509,122 / 18,473,202；验证 AUC 0.815247 / 0.815598 / 0.815407 / 0.815783；峰值显存 858.91 / 920.00 / 1,006.09 / 843.73 MiB。**0.75 档三维度同时劣于 0.50**；**1.00 档参数最多而显存最低**。 |
| **LCA 9 层** | 完成两档：`r=0.25` 参数 **16,342,242**、AUC **0.815546 / 0.815991**、显存 **1,267.93 MiB**；`r=0.50` 参数 **18,100,050**、AUC **0.815865 / 0.816260**、显存 **1,377.96 MiB**（22 轮早停）。两档均显示加深网络 AUC 只涨约 3×10⁻⁴、显存却涨约 50%。其余两档重启后排队中。 |
| **组件消融** | 三项已排队（去掉指数交叉 / 去掉线性交叉 / 去掉三路损失）。基准复用 5 层 `r=0.50`。**三项参数量与基准相同，闸门对它们无效**，须靠层数与损失模式校验。 |
| **BSW-Tri** | 已实现并通过函数级验证。精度配对实验排队中，只报单对差值。 |
| **KDD12** | 公开渠道均不可得（reczoo 401、Kaggle 404、官网 404）。**仅引用论文值，不本地复现**，理由见报告 5.8.1。 |
| **基线模型对比** | **未开展**。模型库要求 fuxictr ≥ 2.3.7，作者仓库写死 2.0.1，接口不兼容。取舍见报告 5.3。 |
| **运行方式** | 单卡严格串行，队列带进程锁与互斥检查。训练期间不解压、不转 HDF5、不扫大文件。全部实验单卡串行执行。 |

**报告进度**：25 页，2 图 6 表，含中英文摘要、目录、图表清单、参考文献与致谢。所有数字均经脚本核对，可追溯至原始日志。

---

## 二、目录结构

```
course_ctr_fcn_20261118/
├── code/
│   ├── FCN_repo/           作者原始仓库（零改动，复现基准）
│   ├── src/                改进实现（LCA 参数化 + Tri-BCE 软权重）
│   └── configs/            20 个 expid 配置（含 LCA 四档与 BSW 五档）
├── tools/                  工具脚本（44 个）
├── scripts/                早期探索脚本
├── report/                 课程设计报告
├── data/                   不入库（35 GB）
│   ├── Criteo_x4_10_h5/    h5 成品
│   ├── raw/                原始压缩包
│   ├── Avazu_x4/           CSV
│   ├── ML_1M/              重建的 CTR 表
│   ├── ML_1M_raw/          MovieLens 原始包
│   ├── iPinYou/            CSV
│   └── KKBox_x1/           CSV
└── runs/                   不入库（实验输出）
```

---

## 三、关键事实（勿重复调研）

### 3.1 环境

```
加速卡 : 海光 DCU K500SM_AI (gfx928, 120 CU, 63.98 GiB)
DTK    : 26.04      必须先 source /opt/dtk-26.04/env.sh
PyTorch: 2.7.1+das.opt1.dtk2604
Python : 3.11.9（/usr/local/bin/python3）
框架   : fuxictr==2.0.1
必锁   : scikit-learn==1.4.2（≥1.5 移除 log_loss 的 eps 参数，第 2 轮后崩）
         numpy==1.25.0
cgroup : 6 核 CPU / 115 GB 内存
```

**外网**（此前误判为无外网，已更正）：
```bash
source /root/private_data/.ai_user_info/ai_proxy
# http(s)_proxy -> 10.15.100.43:3120；no_proxy 含 ksai.scnet.cn
# 实测 github/pypi/huggingface 均 HTTP 200
```

### 3.2 各数据集超参**各不相同**（关键，不能一套配置通吃）

| 数据集 | batch | emb_dim | dropout | exp层 | lin层 | heads | batch_norm |
|---|---|---|---|---|---|---|---|
| **Criteo** | **8192** | 16 | 0.1 | 4 | 1 | 1 | **False** |
| **Avazu** | 10000 | 16 | **0** | 4 | 4 | **4** | True |
| **KKBox** | 10000 | **128** | 0.2 | 4 | **0** | 1 | True |
| **iPinYou** | 4096 | 16 | **0.3** | **0** | 4 | 2 | True |
| **ML-1M** | 4096 | 16 | 0.1 | **2** | **3** | 1 | True |

来源：`code/FCN_repo/config/model_config.yaml`。
反直觉点：KKBox 的 emb_dim=128；iPinYou 的 exp 层=0（无 ECN）；Avazu heads=4；Criteo 是唯一 batch_norm=False。

### 3.3 论文正文与作者实际实现**三处不一致**（一律以后者为准）

| 项目 | 论文正文 | 作者实现 |
|---|---|---|
| Criteo batch_size | 10000 | **8192**（日志 4477 batches 可反证） |
| 分桶规则 | `⌊log2(x)⌋` | `⌊(ln x)²⌋` |
| `x ≤ 2` 时 | 映射到 1 | 保留原值（0/1/2） |

### 3.4 数据集规模（论文 Table 2）

| 数据集 | 实例数 | 字段 | 特征数 | 我们的核对 |
|---|---|---|---|---|
| Criteo | 45,840,617 | 39 | 910,747 | ✅ 精确相符 |
| iPinYou | 19,495,974 | 16 | 665,765 | ✅ 精确相符 |
| KKBox | 7,377,418 | 13 | 91,756 | ✅ 精确相符 |
| Avazu | 40,428,967 | 24 | 3,750,999 | 数量精确相符，日期派生字段使用代理 |

---

## 四、数据集准备

```bash
source /root/private_data/.ai_user_info/ai_proxy
P=/public/home/zengzhicun/user/huanghaijun/projects/course_ctr_fcn_20261118
mkdir -p $P/data/raw && cd $P/data/raw

# 三个数据集（reczoo 官方发布版）
for ds in iPinYou_x1 KKBox_x1 Avazu_x4; do
  curl -sSL -o ${ds}.zip "https://huggingface.co/datasets/reczoo/${ds}/resolve/main/${ds}.zip"
done

# 解压
cd $P/data
unzip -q raw/iPinYou_x1.zip -d iPinYou
unzip -q raw/KKBox_x1.zip  -d KKBox_x1
unzip -q raw/Avazu_x4.zip  -d Avazu_x4
```

**压缩包很小**（iPinYou 208 MB / KKBox 963 MB / Avazu 1.3 GB），解压后 CSV 约 2 GB / 1 GB / 4.7 GB。

---

## 五、性能优化清单（当前主线）

目标：**在 6 核 / 115 GB 的小机器上跑起来，且不改变数值结果**。

| # | 问题 | 位置 | 现状 | 优化方向 |
|---|---|---|---|---|
| 1 | `convert_to_bucket` 逐元素 Python 调用 | `fuxictr.datasets.criteo` | 4.77 亿次调用，约占预处理 99% 时间 | 向量化 `np.floor(np.log(arr)**2)`；本条为计划项，未做对照实测 |
| 2 | `read_csv` 一次性全量载入 | `FeatureProcessor.read_csv` | `pd.read_csv(dtype=object)`，Criteo 峰值 45 GB | 改 `chunksize` 流式 |
| 3 | `preprocess` 新建列时旧列未释放 | `convert_to_bucket` 的 `.map()` | 峰值高于理论值约 5% | 原地替换 |
| 4 | 训练与重 IO 任务并行 | 操作纪律 | 实测把 ep7 从 260 s 拖到 **1266 s** | 串行：训练期间不做重 IO |

> **优化铁律**：任何改动必须先用 Criteo 已验的 `Σvocab = 910,747` 与 `I1 = 44` 做回归测试。
> 只要一个桶的归属变了，这两个数就对不上——**这是免费的精确判据**。

---

## 六、基线

论文要求 16 个基线。FuxiCTR 官方 `model_zoo` 提供 **12 个现成实现**（与作者同一框架）：

```
DCN(DCNv1) DCNv2 DeepFM WideDeep PNN xDeepFM AutoInt AFN
EDCN MaskNet EulerNet FinalMLP
```

缺 3 个：`FINAL`（SIGIR'23）、`RFM`（2024）、`DLF`（2025）——引用 reczoo Open Benchmarking 公开榜单值，报告中标注来源。

**超参策略**：每个基线使用该作者为该数据集给出的配置；仅对 FCN / DCNv1 / DCNv2 做 dropout 网格搜索。

---

## 七、跑实验

各任务完成后，核对原始日志、参数量闸门与最终指标，再回填报告。

```bash
source /opt/dtk-26.04/env.sh
P=/public/home/zengzhicun/user/huanghaijun/projects/course_ctr_fcn_20261118
cd $P

# 以下是复跑入口；已有队列运行时不要重复启动。
# Criteo 已核验的四种子基线
python3 tools/run_e0_baseline_v2.py \
  --repo code/FCN_repo --workdir . --data-root data \
  --seeds 2025,2026,2027,2028 --exp-layers 4 --lin-layers 1 --epochs 30

# 分别采用作者模型和种子；参数量不符时不启动训练。
python3 tools/run_repro_multi.py --workdir . --dataset ipinyou --seeds 2024 --original-model --expected-params 21571266
python3 tools/run_repro_multi.py --workdir . --dataset kkbox --seeds 2025 --original-model --expected-params 22850322

# 依次扫描 5 层和 9 层，然后从结果与训练日志生成四维对比。
python3 tools/run_lca_scan.py --workdir . --group 5L
python3 tools/run_lca_scan.py --workdir . --group 9L
python3 tools/analyze_lca.py --workdir . --out analysis.md

# 复用已完成且过闸门的 5 层 r=0.50 硬权重结果，不重跑基线。
python3 tools/run_bsw_pair.py --workdir .
```

iPinYou 与 KKBox 的闸门值已通过使用实际特征字典的 CPU 构造核验，这不是模型精度结果。

---

## 八、注意事项

1. **重跑转换前必须 `rm -f data/*/feature_map.json`**。残留的 feature_map 会让 `build_dataset` 打 `Skip rebuilding` 并静默跳过——「秒完成并报成功」但 h5 是空的。
2. **训练期间不要跑重 IO**（数行、解压、转 h5）。实测 `wc -l` 扫大文件会把每轮从 260 s 拖到 1266 s。
3. **作者 `checkpoints/` 下有两批日志，来自两个代码库**。同目录 `FCNv2_Criteo.log` 是旧实现（3ECN+3LCN，16,138,194 参数），**用 HEAD 代码复现不出**，不能作基准。基准是 `FCNv2_Criteo_016_cde6d2ff.log`（exp=4/lin=1，16,532,562）。

---

## 九、引用

```bibtex
@inproceedings{fcn2026,
  title     = {FCN: Fusing Exponential and Linear Cross Network for Click-Through Rate Prediction},
  booktitle = {Proceedings of the 32nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining},
  year      = {2026},
  doi       = {10.1145/3770854.3780177}
}
```
