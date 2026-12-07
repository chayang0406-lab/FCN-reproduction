# 第五章和第六章实验插图

从项目根目录运行：

```bash
python paper/plot_scripts/plot_results.py
```

需要 Python 3 和 Matplotlib（支持 `layout="constrained"` 的版本）。图中文字优先使用宋体（macOS 为宋体-简，Windows 为 SimSun），数学符号使用 STIX。可用环境变量 `FCN_PLOT_FONT` 指定本机中文字体文件。默认从 `paper/figdata/` 读取七份服务器导出 CSV 及冷启动、已知字段词表两份摘录，向 `paper/figures/chapter5/` 和 `paper/figures/chapter6/` 各图输出 PDF、SVG 和 320 DPI PNG。`--paper-dir` 和 `--output-dir` 可覆盖输入和输出路径。SVG 保留可编辑文字，使用其他电脑打开时需要相应字体。

## 图注与插入位置

| 图 | 建议插入位置 | 数据与文件 | 建议图注 |
| --- | --- | --- | --- |
| 1 | 5.2.3 方案 C 字段筛查后，6.1.1 交叉引用 | `field_robustness.csv` → [field_importance](../figures/chapter5/field_importance.pdf) | iPinYou 原始 FCN 的逐字段缺失 AUC 降幅。完整扫描使用种子 2024，蓝色标出 slotid 和 useragent，橙色标出 IP。横轴为完整输入 AUC 减缺失输入 AUC，负值表示缺失后 AUC 略升。 |
| 2 | 6.1.2 不同缺失场景下的鲁棒性评估 | `field_robustness.csv`、`random_missing.csv` → [input_robustness](../figures/chapter6/input_robustness.pdf) | iPinYou 的整列缺失与样本级随机缺失对照。图 (a) 使用全量测试集，柱高为均值，空心点为逐种子降幅。图 (b) 使用约 80 万条测试样本，两个遮蔽种子的降幅取算术均值，空心点按实际测试概率绘制并做微小横向错位。两个子图使用各模型各自的完整输入读数作为基准。 |
| 3 | 6.2.1 训练时间窗口 | `temporal_window.csv` → [temporal_window](../figures/chapter6/temporal_window.pdf) | ML-1M 的训练窗口及固定验证与测试区间。窗口按排序后的交互分位表示，条内数字为训练样本数。 |
| 4 | 6.2.2 重采样对照结果后 | `time_decay.csv`、`tools/build_ml1m_decay.py` → [time_decay](../figures/chapter6/time_decay.pdf) | ML-1M 的指数采样权重及不同样本覆盖率。图 (a) 为源码定义的归一化时间秩上的未归一化权重，图 (b) 为不同样本数及相对全历史窗口的覆盖率。全历史等权与训练窗口图的 0%–80% 共用同组运行。 |
| 冷启动（备存） | 结果在 6.2.3 正文中报告 | coldstart_summary.csv → [coldstart_performance](../figures/chapter6/coldstart_performance.pdf) | iPinYou 的冷启动编码与分组预测表现。图 (a) 为两种编码机制，图 (b) 为三个字段的 OOV 子集和其余样本的 AUC。 |
| 5 | 6.3.2 校准收益与决策阈值结果后 | `decision_profit.csv` → [decision_profit](../figures/chapter6/decision_profit.pdf) | Beta 校准前后的累计离线收益与收益差。数据来自 `decision_beta.py` 在 `clean_base_s2024` 上的运行打印，原始 JSON 未落盘。区间为 150 次有放回重采样导出的 95% 分位区间，实心点表示区间不含零，空心点表示区间包含零。收益为离线估算，单位为投放成本的千倍。 |
| 6 | 6.4.2 重训稳定性结果后，6.4.3 引用子图 (c) | `seed_stability.csv` → [seed_stability](../figures/chapter6/seed_stability.pdf) | 随机种子配对及集成结果。图 (a)、(b) 基于约 410 万条测试样本，细线连接相同随机种子，粗横线为五个种子的均值。图 (c) 单独报告约 80 万条测试子集的单模型均值和集成 AUC。 |
| 7 | 6.4.1 分群评估结果后 | `group_performance.csv` → [group_performance](../figures/chapter6/group_performance.pdf) | iPinYou 四个字段的 19 个群体的组内 AUC、样本量及点击率。模型为原始 FCN，种子为 2024；虚线为同次运行的全量测试 AUC。只展示导出文件中样本量不少于 5 万的群体。 |
| A | 6.1 开头 | 第 6.1 节实验设计 → [scene_missing_features](../figures/chapter6/scene_missing_features.pdf) | 广告点击率预测中的不同特征缺失场景。矩阵每行表示一个样本，每列表示一个字段，比较正常输入、整列缺失和样本级随机缺失。 |
| B | 6.3.2 决策公式前 | 第 6.3.2 节实验设计与收益口径 → [scene_ad_decision](../figures/chapter6/scene_ad_decision.pdf) | 从 FCN 点击概率预测到 Beta 校准、阈值投放与离线收益评价的机制示意。 |

## 口径核对与缺项

- 七份 CSV 的数据行数依次为 44（字段鲁棒性）、9（随机缺失）、9（训练窗口）、12（时间衰减）、6（收益）、14（稳定性）、19（分群）。字段扫描和整列缺失对照用不同批次的基线。完整扫描用导出的 `-delta_auc`；整列缺失对照逐行用 `auc_full − auc_missing`。图 (2a) 比较原始 FCN 与分阶段遮蔽，分别覆盖 4、5 个种子；裁剪组合仅在正文表中报告。图 (2b) 只有原始 FCN 的 2024 种子和分阶段遮蔽的 2024、2025 种子，组合模型缺少相同口径的随机缺失记录。
- 时间权重公式来自 `tools/build_ml1m_decay.py`。训练段内第 `i` 条记录的时间秩为 `i/max(m−1,1)`，未归一化权重为 `exp(lambda * rank)`，重采样概率再除以权重总和。等权重采样是单独的结果对照。时间窗口和衰减图共享的全历史基线已按种子校验 AUC、LogLoss、训练轮数及样本数完全相同。
- 收益差等于校准后累计收益减原始累计收益。绘图仅为显示将收益和区间同时除以 1000，直接绘制原区间端点。CSV 无投放样本数，绘制投放量需要每档 `rho` 下校准前后的入选计数。
- 集成子集只有汇总 AUC。补充集成 LogLoss 或离散度，需要同一 80 万条样本上各组合的逐组指标或逐样本预测。
- 分群文件只给一个模型，缺少同群体的其他模型读数和 `p95/p5`。配对比较需要相同测试划分、相同分组编号下的各模型指标。
- CSV 的来源和划分取自 [原始导出说明](../figdata/README.md)。当前本地工作树未找到 `tools/extract_figdata.py`，因此本次核验从已导出的 CSV 开始。场景 A、B 是机制示意，来源为论文实验设置，未使用业务观测数据。

冷启动汇总由编辑前第 6.2.3 节原表逐行摘录，保留原有精度，图中呈现汇总读数。时间衰减 CSV 的 n_train 在该图按原时间衰减表的不同样本数解释；等权重采样计数约为 505,000。

字段词表摘录 field_vocab_known.csv 中的 IP 词表规模 574,902 来自改图前第 5.2.3 节及本次提供的数值。其余 15 个字段缺少同口径特征映射，图中以横线标记。缺失 AUC 降幅按完整输入 AUC 减缺失输入 AUC 计算。
