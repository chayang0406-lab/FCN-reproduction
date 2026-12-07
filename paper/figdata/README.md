# 第六章插图数据

本目录的 CSV 全部由 `tools/extract_figdata.py` 从服务器上的实验记录导出，未经手工修改。
所有数值来自实际运行日志与评估结果文件，**没有虚构或补造数据**。

数据来源均为 iPinYou（重划分后：训练 13,855,733 / 验证 1,539,525 / 测试 4,100,716）与 ML-1M（1,000,209 条交互）。

---

## 1. `field_robustness.csv`

逐字段缺失的鲁棒性。列：`model, seed, field, auc_full, auc_missing, delta_auc, delta_logloss`

- 来源：`results/missfeat_clean_base_s2024.json`（16 字段全扫描）、
  `results/robust_clean_base.json`、`results/robust_clean_drop.json`、`results/robust_compare.json`
- `delta_auc = auc_missing − auc_full`，负值表示缺失后下降

**覆盖范围（重要）**：

| 模型 | 种子数 | 字段覆盖 |
|---|---|---|
| clean_base | 1（2024） | **全部 16 个字段** |
| clean_base | 4（2024/2025/2027/2028） | 仅 slotid、useragent |
| clean_drop | 5 | 仅 slotid、useragent |
| cnoip（删 IP） | 3 | 仅 slotid、useragent |
| ccombo（删 IP+遮蔽） | 2 | 仅 slotid、useragent |

**限制**：完整的 16 字段扫描只跑过 1 个种子，因此该表无法给出逐字段的跨种子标准差。
只有 slotid 与 useragent 两项有多种子数据。原始数据已丢失，无法补跑。

---

## 2. `random_missing.csv`

样本级随机缺失。列：`model, seed, q, auc`

- 来源：`results/sample_missing.json`
- `q` 为每条样本每个字段被置为 OOV 的概率，`q=0` 即完整输入
- 测试样本 80 万条
- 基线 1 个种子，分阶段遮蔽 2 个种子

---

## 3. `temporal_window.csv`

训练时间窗口。列：`config, train_start_frac, train_end_frac, n_train, seed, auc, logloss, epochs`

- 来源：`logs/ml1m_w04_s*.log`、`logs/ml1m_w48_s*.log`、`logs/ml1m_w08_s*.log`
- 时间以 ML-1M 交互时间轴的**分位区间**表示（0.0–0.4、0.4–0.8、0.0–0.8）；
  数据本身不含绝对日期，故不给起止时间戳
- 验证集固定 80%–90%，测试集固定 90%–100%
- `epochs` 为实际训练轮数（含早停）

---

## 4. `time_decay.csv`

时间衰减加权。列：`config, decay_lambda, n_train, seed, auc, logloss, epochs`

- 来源：`logs/ml1m_u80*.log`、`ml1m_d10*.log`、`ml1m_d30*.log`、`ml1m_boot*.log`
- 无种子后缀的日志对应种子 2025
- `decay_lambda` 取 `0.0` 为全历史等权，`1.0` 与 `3.0` 为指数衰减强度，
  `boot` 表示等权重有放回重采样（对照组，不是衰减）
- 测试集为时间轴最后 10%

**注意**：`ml1m_w08`（时间窗口 0–80%）与 `ml1m_u80`（全历史等权）是同一组配置，两组读数完全相同。

---

## 5. `decision_profit.csv`

离线投放收益。列：`rho, raw_profit, calib_profit, diff, diff_ci_low, diff_ci_high`

- 来源：`tools/decision_beta.py` 在 `clean_base_s2024` 上的运行输出（该脚本未落盘 JSON，
  数值取自运行打印结果）
- `rho = 点击价值 / 投放成本`；阈值 `p > 1/rho` 时投放；单条收益 `rho·y − 1`
- 校准器：Beta 校准，在验证集拟合后作用于测试集
- 置信区间：测试集有放回重采样 150 次得到的 95% 分位区间
- **这是离线估算**，收益按测试集真实点击累加，不等同于线上业务收益

---

## 6. `seed_stability.csv`

随机种子稳定性。列：`model, seed, auc, logloss, epochs`

- 前 10 行：`clean_base` 与 `clean_drop` 各 5 个种子，全量 410 万测试集
- 后 4 行：集成结果，来自 `tools/seed_ensemble.py`，测试子集 **80 万条**（与前面口径不同，不可混算）
  - `ensemble5`：5 种子预测平均
  - `ensemble3_mean` / `ensemble2_mean`：10 组随机组合的均值
  - `single_mean`：5 个单模型的均值

---

## 7. `group_performance.csv`

分群性能。列：`field, segment, n, n_pos, ctr_pct, auc, auc_gap_vs_overall`

- 来源：`results/segments_clean_base_s2024.json`
- 模型 `clean_base` 种子 2024，全量测试集，整体 AUC 0.783833
- `segment` 为脱敏后的取值编号，分组字段共四个：
  `adexchange`（5 段）、`slotprice`（5 段）、`slotformat`（3 段）、`slotvisibility`（6 段）
- `auc_gap_vs_overall` 为段内 AUC 与整体 AUC 之差
- 只保留样本量 ≥ 5 万的段

---

## 复现方式

```bash
cd <项目根目录>
/opt/conda/envs/fcn_cy/bin/python tools/extract_figdata.py
# 输出到 /tmp/figdata/*.csv
```

脚本依赖 `logs/` 与 `results/` 下的原始文件，不依赖已丢失的 `/tmp` 数据集。
