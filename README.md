# FCN 复现与环境迭代（海光 DCU / NVIDIA RTX 4090 双平台）

复现 **FCN: Fusing Exponential and Linear Cross Network for CTR Prediction**（KDD'26，DOI `10.1145/3770854.3780177`，arXiv `2407.13349v8`），
在现有开源实现基础上做**可移植性/性能优化**，并补齐论文要求的多数据集与基线对比。

> 本文档是项目索引。课程报告见 [`report/课程设计报告.md`](report/课程设计报告.md)。

## 论文

与本仓库代码和实验结果对应的 LaTeX 论文源码位于 [`paper/`](paper/)，最新编译版为 [`paper/main.pdf`](paper/main.pdf)。论文中的实验配置、模型参数量和结果表应与仓库内实际运行记录同步更新。

**仓库**：https://github.com/buzhimingLF/FCN-Fusing-Exponential-and-Linear-Cross-Network-for-Click-Through-Rate-Prediction

---

## 零、面向真实广告场景的改进（2026-12-06）

本轮不再以 AUC/参数量为目标，而是针对广告 CTR 系统里**真实会发生的问题**做改进并量化效果。
完整记录见 [`docs/真实场景改进汇总.md`](docs/真实场景改进汇总.md) 与论文第 6 章。

| 编号 | 真实问题 | 做法 | 结论 |
|---|---|---|---|
| **P4** | 上游特征服务故障，模型直接崩 | 训练时随机丢弃整个字段（课程式） | ✅ **有效** |
| P1 | 兴趣漂移，模型上线后衰减 | 时间衰减加权 | ❌ 负结果 |
| P2 | 新广告位冷启动 | 低频值哈希分桶 | ❌ 负结果 |

### 唯一有效的改进：课程式字段丢弃

**问题**：实测缺 `slotid` 时 AUC 下降 0.061、缺 `useragent` 下降 0.041。

**做法**：训练前 63% 的步数里，以 `p=0.1` 概率把每个字段整列置为 OOV（让模型学会用其他字段兜底），
之后关闭丢弃、用干净数据微调。**推理逻辑完全不变。**

**结果**（iPinYou，5 种子，410 万条完整测试集）：

| 配置 | 完整 AUC | 缺 slotid 降幅 | 缺 useragent 降幅 |
|---|---|---|---|
| 基线 | 0.783214 ± 0.001556 | 0.0647 | 0.0302 |
| **p=0.1 + 后段微调** | **0.784075 ± 0.000777** | **0.0327（−49%）** | **0.0217（−28%）** |

配对差 +8.6×10⁻⁴，`t=1.09`（df=4）→ **精度无显著变化**；鲁棒性近乎减半；种子波动同时从 1.56×10⁻³ 降到 7.8×10⁻⁴。

```yaml
model: FCNv1FieldDrop
field_drop_prob: 0.1
field_drop_until_step: 45000
```

### 两个负结果（同样有价值）

- **时间衰减无效**：重采样实现的掉点全部来自"样本多样性损失"（等权 bootstrap 对照同样掉 0.023）；
  保留全量样本时，近期加权与均匀加权的差异仅 −4.7×10⁻⁴（`t=−0.23`）。**本数据规模下数据量是瓶颈，不是时效性。**
- **冷启动无法靠 ID 编码解决**：新广告位（占 4.5% 流量）AUC 仅 0.600；256 桶哈希后仍为 0.596。
  冷启动 AUC 高于 0.5 说明模型已在利用其他字段，哈希只改编码、不引入信息。需引入内容侧特征。

### 配套工具

| 工具 | 作用 |
|---|---|
| `tools/deploy_audit.py` | 一条命令输出：参数归因、字段置换/缺失影响、可删字段与节省量 |
| `tools/robust_compare.py` | 缺失鲁棒性对比 |
| `tools/coldstart_eval.py` / `coldstart_hash.py` | 冷启动测量 |
| `tools/hash_rare.py` | 低频值哈希分桶 |
| `tools/build_ml1m_decay.py` / `build_ml1m_dup.py` | 时间衰减的两种实现 |

---

## 一、当前状态（2026-12-05）

### 1.1 复现结果（iPinYou / KKBox 已完成）

在 **NVIDIA RTX 4090 单卡**上，用作者公开代码与超参，两个数据集均复现成功：

| 数据集 | 模型 | TEST AUC | TEST Logloss | 论文报告 | 作者本人日志 | 判定 |
|---|---|---|---|---|---|---|
| **iPinYou** | FCNv1 (=FCNp) | **0.7848257** | **0.0055336** | 0.7848 / 0.005529 | 0.784827 / 0.005534 | ✅ 差 1e-6 |
| **KKBox** | FCNv1 (=FCNp) | **0.8566949** | **0.4747218** | 0.8567 / 0.4754 | 0.855871 / 0.475116 | ✅ 差 0.000005 |
| **KKBox** | FCNv2 (=FCNsp) | **0.8551047** | 0.4811236 | 0.8551 / 0.4754 | — | ✅ AUC 精确吻合 |

**iPinYou 的强证据**：参数量 21,537,982 与作者日志**完全相同**，早停轮次同为第 19 轮，逐 epoch 曲线最大偏差 1e-4。

> 完整报告：[`report/复现报告.md`](report/复现报告.md)

### 1.2 改进探索：去相关假设的三次检验

复现完成后，针对"融合层增益被分支同质化卡住"做了三轮干预，最终得到一个反直觉结论：**两分支的高度相关是性能来源，不是缺陷。**

| 方案 | 干预机制 | iPinYou ΔAUC | KKBox ΔAUC |
|---|---|---|---|
| D-FCN λ=0.05 | 损失惩罚 | **+0.0008** | −0.0025 |
| D-FCN λ=0.002 / 0.005 | 损失惩罚 | — | −0.0025 |
| **DE-FCN** | 结构解耦（双 embedding） | **−0.0228** | 未测 |

关键数据：
- 零成本上界实验（融合权重 α 扫描、逐样本 stacking）证明**任何线性融合的增益上限约 1e-4**
- KKBox 的 λ 剂量-反应：0 / 0.002 / 0.005 / 0.05 → 0.856695 / 0.853945 / 0.854192 / 0.854224，**一碰就掉**
- DE-FCN 把相关性从 0.931 压到 0.622，但 ECN 分支损失恶化 25.6%，AUC 掉 2.3 个点

**结论**：共享 embedding 提供强正则与共同表征，两个分支本该"同源"；强行拆开（惩罚或结构）都会破坏性能。融合的价值不在互补，而在平均降方差。详见报告第十一节。

### 1.3 概率校准（论文未评估的维度）

FCN 全文只报 AUC/Logloss，从未评估概率质量。我们用已训模型做了零成本测量并验证了修复手段：

| 数据集 | 正例率 | ECE（前） | 温度缩放 | 等渗回归 | AUC 变化 |
|---|---|---|---|---|---|
| **KKBox** | 50.4% | **2.730%** | 0.847%（−69%） | **0.243%（−91%）** | 温度缩放不变 / 等渗 −2.6e-5 |
| iPinYou | 0.073% | 0.0066% | 0.0066%（T=1） | 0.0183%（**劣化**） | 等渗 −5.6e-4 |

三条结论：

1. **融合提 AUC 却伤校准**：KKBox 上 ECN 单独 ECE 2.53% → 融合 2.73%（AUC 反而从 0.8556 升到 0.8567）。两个评价维度上最优选择不一致，印证第十一节"融合靠降方差、代价是损失锐度"。
2. **误差是双向的**：全局平均偏差仅 +0.10%，但 ECE 达 2.73%（差 27 倍）——某些区间高估、某些低估。所以单标量的温度缩放上限有限，阶梯式映射的等渗回归能把 ECE 压到 0.24%。
3. **等渗回归依赖拟合集分布**：KKBox 用 valid（同分布）→ 大幅有效；iPinYou 只能用 train（有偏移）→ 反而放大误差 2.8 倍。数据充足用等渗，只有训练集可用时用温度缩放。
4. **改训练目标治不了校准**：把 Brier 项加进 Tri-BCE（λ=1.0）后，KKBox 上 AUC −0.00297、ECE 反而恶化到 3.519%。分支层面看，ECN 的 ECE 改善到 0.67% 而 LCN 恶化到 7.29%，融合后被带偏——**校准只能事后修，不能靠换损失函数内建**。

4. **绝对 ECE 会骗人**（新增）：iPinYou 的绝对 ECE（0.0066%）比 KKBox（2.730%）好 414 倍，但按相对基准率换算，iPinYou 的失准（**8.98%**）反而比 KKBox（**5.42%**）更严重——相对口径才对应竞价的真实定价误差。两者必须并列报告。

5. **跨 10 个模型的稳定性**：同一数据集内 RCE 高度集中（iPinYou 8.2%–11.9%，KKBox 5.4%–7.0%），说明这是固有性质而非噪声；但 DE-FCN 的 RCE 高达 **83.31%**（概率系统性高估 83%），而它的 AUC 只掉 2.3 个点——**AUC 完全没有提示这个量级的问题**。

详见报告第十二节，可靠性图见 `report/figs/reliability_kkbox.png`。

### 1.4 CTR 开放问题盘点（第十四章）

按文献盘点六个开放问题并逐个验证：

| 问题 | 结论 |
|---|---|
| **长尾/冷启动** | ML-1M 上尾段 ECE 是头段的 10.9 倍；分组等渗/分组温度/收缩**三种解法全部失效**——改进须在表征层 |
| **时序漂移** | 时间切分使 AUC **−0.05**（随机切分高估 5 点）；旧数据校准反而 +8.8%，而**用最近 30% 流量重校准可降 46.2%** |
| **特征冗余** | 两个 ID 字段占 ΔAUC 的 87%，occupation 近乎零贡献 |
| 位置偏差 / 迟延反馈 | 数据不可得 |
| 评估维度 | 第十二、十三章已覆盖 |

**第十五章：负采样后的概率校正**。训练集负采样 10% 后，预测均值从 57.7% 被抬到 87.8%（ECE 30.1%）。工业标准的解析修正需要知道采样率 w，且 w 估错即失效（ECE 11.7%）；而**完全不知道 w 的事后等渗校准反而最准（0.40%）**。结论：在有全量留出集的前提下，解析公式是多余的。

**第十七章：分层负采样**。当不同分段的负样本保留率不同（如 city=1 用 10%、其余用 2%），模型不仅概率被抬高（ECE 41.6%），**组间排序也被悄悄损坏**（AUC 0.7365，真实水平约 0.7648）。全局修正公式无法修复排序（单调变换保序），**分组校准可同时修复 ECE 与 AUC（+0.028~0.029，跨 2 数据集 3 个分组变量复现）**。

**第十八～二十一章：超参数与校准**。容量不构成校准约束（校准后收敛）；**批次越小 AUC 越好但原始 ECE 大 3.5 倍**；**ECE 随学习率单调下降是欠拟合造成的表面现象**（最低 ECE 的配置恰是 AUC 最差的）；早停之前训练越久两个指标同时变好，且**校准不能替代充分训练**。统一判断：**原始 ECE 不能单独用于模型选择**。

**第十六章：种子方差**。4 个种子重测后，ML-1M 上 AUC 的种子标准差是 **0.000468**，原始 ECE 的变异系数达 **34%**（0.0070–0.0145）。四组方法间比较（等渗 vs BIC-T、最终 vs BIC 等）**全部不显著**——此前基于单种子的细微结论需按 16.4 的稳健性分级重新审视。

**先例核查（14.10）**：BIC-T 与 校准器凸组合在文献中已有相近做法（ETS 2020 的校准器集成、ICML 2023 的多分支校准），**不应称为新算法**；本课题的真实价值在排序保持性分析（性质 1–3）与评估协议（相对 ECE、留出集验证）。

### 1.5 模型改进实验（16 小时自主实验，2026-12-04/05）

**目标**：在保证原 FCN 基线可用的前提下，寻找可测量的改进。

**共 29 组实验**（含多种子复测），详细记录见 [`report/FCN_EXPERIMENT_REPORT.md`](report/FCN_EXPERIMENT_REPORT.md) 与 [`report/EXPERIMENT_LOG.md`](report/EXPERIMENT_LOG.md)。

**核心结果一：基线完全可复现**

新增 `FCNv1Fusion(fusion="avg")`，与原始 FCNv1 逐位一致：
TEST AUC `0.7848257`（原 0.784826）、LogLoss `0.00553357`、参数量 `21,537,982`。

**核心结果二：iPinYou 上去掉 IP 字段，参数减少 87.1%**

| 配置 | 种子数 | TEST AUC | 参数量 |
|---|---|---|---|
| 基线 FCNv1 | 5 | 0.783214 ± 0.001556 | 21,537,982 |
| **去掉 IP 字段** | 5 | 0.782810 ± 0.000583 | **2,772,894** |

配对 t 检验：差 `−0.00040`，`t = −0.56`，**不显著**；且种子方差降到 1/3.7。
证据链：模型剖析（98.9% 参数在嵌入层）→ 字段置换重要性（IP 贡献仅 +0.00029）→ 删除重训验证。

**核心结果三：ML-1M 最优配置 = dim64 + genre 修复，AUC +1.72e-3（t=8.62）**

| 配置 | 种子数 | TEST AUC | 参数量 |
|---|---|---|---|
| dim16（原基线） | 8 | 0.822193 ± 0.000387 | 212,434 |
| **dim64 + genre 修复** | **4** | **0.823911 ± 0.000290** | 1,433,810 |
| dim128 + genre 修复 | 2 | 0.823935 | 4,473,234 |

**进一步叠加 LCA 压缩率参数化（方案 A）：**

| 配置 | 种子数 | TEST AUC | 参数量 |
|---|---|---|---|
| dim16 基线 | 8 | 0.822193 | 212,434 |
| dim64 + genre 修复（r=0.50） | 4 | 0.823911 | 1,433,810 |
| **dim64 + genre + r=1.00** | 2 | **0.824424** | 2,233,042 |
| dim128 + genre + r=1.00 | 2 | 0.823329 | 7,677,330 |

最终最优：**dim64 + genre 修复 + r=1.00，0.824424（相对基线 +2.23e-3）**。
实现见 `code/FCN_repo/src/FCNv1_lca.py`（r=0.50 时参数与原实现完全一致：212,434）。

**核心结果四：发现并修复 ML-1M 数据编码 bug**

`genre` 声明为 sequence，但 CSV 用 `|` 分隔而 FuxiCTR 的配置键是 `splitter`（默认 None），
导致每个类型组合成为独立类别（vocab 301 而非 18），`max_len` 完全失效。
修复后 vocab 301→20、genres 真正多热（`max_len=6` 覆盖 1–6 个类型的实际分布）。
该修复在 dim16 下精度无变化（genre 被 movie_id 覆盖），但在 dim64 下贡献 +0.55e-3。
数据审计确认这是 ML-1M 唯一的编码问题（year 81 个取值全部解析成功）。

**核心结果五（负结果）：所有结构类改动均无增益**

可学习融合、门控融合、FM 二阶项、线性直通、ECN 加深等 6 个变体全部落在种子噪声内。

**关键方法学发现**：

- iPinYou 基线 5 个种子的 AUC 极差达 **4.18×10⁻³**（标准差 1.56×10⁻³），
  **大于本轮所有单因素改动的效应量**——单种子比较在该数据集上不可用。
- iPinYou 的 `valid.h5` 与 `test.h5` **逐元素完全相同**（原始包只有 train/test），
  所有指标含模型选择偏差；实测偏差约 6.7×10⁻⁵（因验证曲线平坦，量级很小）。
- 同一改动在两个数据集上可能结论相反（dim8 在 ML-1M 可测出 −1.4×10⁻³，在 iPinYou 测不出），
  因为可测性取决于数据集信噪比。

**新增文件**

| 文件 | 说明 |
|---|---|
| `code/FCN_repo/src/FCNv1_fusion.py` | 融合方式变体（avg / scalar / linear / gate） |
| `code/FCN_repo/src/FCNv1_enh.py` | 结构增强（FM 项、Wide 直通） |
| `tools/profile_model.py` | 参数量分解、推理延迟、显存 |
| `tools/field_perm.py` | 字段级置换重要性 |
| `tools/check_data2.py` | 数据规模/标签率/跨集重叠检查 |
| `tools/cmp_vt.py` | valid/test 一致性检查 |
| `tools/h5conv_prune.py` | 支持 `--min-count` 的数据转换 |
| `tools/h5conv_drop.py` | 支持 `--drop-field` 的数据转换 |
| `tools/build_ml1m_genre2.py` | genre 分词修复版 ML-1M 构建 |
| `report/FCN_EXPERIMENT_REPORT.md` | 完整实验总结（498 行） |
| `report/EXPERIMENT_LOG.md` | 逐实验记录 |

---

### 1.6 任务进度

| 项 | 状态 |
|---|---|
| 环境（NVIDIA 4090 / CUDA 13.0 / torch 2.6.0 / fuxictr 2.0.1） | ✅ 可用 |
| **iPinYou 复现（FCNv1）** | ✅ **完成，AUC 78.4826（作者 78.4827）** |
| **KKBox 复现（FCNv1 / FCNv2）** | ✅ **完成，AUC 85.6695 / 85.5105** |
| 数据：iPinYou | ✅ h5 已生成，Σvocab=665,765 **与论文精确相符** |
| 数据：KKBox | ✅ h5 已生成，Σvocab=91,756 **与论文精确相符** |
| 数据：Criteo | ✅ 完成（h5 三份，Σvocab=910,747 与作者 39/39 相符） |
| 数据：Avazu | ⚠️ 已解压，行数待复核（首次统计受 IO 干扰） |
| E0 基线 8 种子 | 🔄 运行中（seed2025 完成，2026 进行中） |
| 基线模型（12 个） | ⏳ 代码已就位（FuxiCTR model_zoo），待接入 |
| 性能优化 | ⏳ 待开展（见 §五） |

---

## 二、目录结构

```
course_ctr_fcn_20261118/
├── code/
│   ├── FCN_repo/           作者原始仓库（零改动，复现基准）
│   ├── configs/            15 个 expid 配置
│   ├── configs_h5_author/  ★ 复现用配置（严格照抄作者日志超参）
│   └── src/                改进实现（LCA 参数化 + Tri-BCE 软权重）
├── tools/                  工具脚本
│   ├── run_expid_fixed.py  修正版训练入口（绕开官方脚本三处缺陷）
│   ├── h5conv.py           ★ CSV→h5 通用转换（含 vocab 双校验）
│   └── build_h5_any.py     ★ 按 dataset_config 驱动的转换脚本
├── report/                 课程设计报告 + ★ 复现报告.md
└── data/                   不入库（28 GB）
    ├── raw/                三数据集 zip
    ├── ipinyou_x1_h5/      h5 成品
    ├── kkbox_x1_h5/        h5 成品
    └── Criteo_x4_10_h5/    h5 成品
```

> 说明：`docs/`（过程草稿）与 `scripts/`（早期探索脚本）已移出版本控制，保持仓库精简；本地备份于仓库外。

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

**本次复现环境（NVIDIA，2026-11-21）**：

```
加速卡 : NVIDIA GeForce RTX 4090 (24 GB, 24564 MiB)
驱动   : 580.82.07 / CUDA 13.0
PyTorch: 2.6.0+cu124
Python : 3.11（conda env fcn_cy）
框架   : fuxictr==2.0.1（与作者要求一致）
```

两套环境共用同一份模型代码，迁移只改 torch 安装方式（DTK 版 → CUDA 版），**代码零改动**，指标仍可复现到 1e-6。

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
| Avazu | 40,428,967 | 24 | 3,750,999 | ⚠️ 待复核 |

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
| 1 | `convert_to_bucket` 逐元素 Python 调用 | `fuxictr.datasets.criteo` | 4.77 亿次调用，约占预处理 99% 时间 | 向量化 `np.floor(np.log(arr)**2)`，预期快 20–50× |
| 2 | `read_csv` 一次性全量载入 | `FeatureProcessor.read_csv` | `pd.read_csv(dtype=object)`，Criteo 峰值 45 GB | 改 `chunksize` 流式 |
| 3 | `preprocess` 新建列时旧列未释放 | `convert_to_bucket` 的 `.map()` | 峰值比预期高 5% | 原地替换 |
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

```bash
source /opt/dtk-26.04/env.sh
P=/public/home/zengzhicun/user/huanghaijun/projects/course_ctr_fcn_20261118
cd $P

# E0 基线（8 种子）
python3 tools/run_e0_baseline_v2.py \
  --repo code/FCN_repo --workdir . --data-root data \
  --seeds 2025,2026,2027,2028,2029,2030,2031,2032 \
  --exp-layers 4 --lin-layers 1 --epochs 30
```

`--epochs 30` 是安全上限（作者 19 轮是早停结果）；实测首种子 23 轮自然早停，未触及。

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
