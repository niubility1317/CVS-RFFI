# PGT2 论文替换表与 WiSig 恢复消融

[两张表的 PDF 预览](PGT2_tables.pdf) · [主表 LaTeX](matched_main.tex) · [主表 CSV](matched_main.csv) · [WiSig 消融 LaTeX](wisig_ablation.tex) · [WiSig 消融 CSV](wisig_ablation.csv)

**正式版本采用 PAGR-Net（PGT2）。** 同一数据集内，三份原始 PAMF 识别器共用一个冻结恢复器。以下为三个识别器种子的均值与样本标准差，单位为 %。两个数据集使用相同架构与读出规则，权重分别训练。干净信号单独统计。六景为六种受扰条件等权平均，Macro-F1 先按每景计算。

| 数据集 | 恢复器 | 干净准确率 | 六景准确率 | 六景 Macro-F1 |
|---|---|---:|---:|---:|
| WiSig | 原始输入 | 88.29 ± 1.06 | 71.16 ± 0.41 | 70.97 ± 0.41 |
| WiSig | DURA-LU | 88.33 ± 1.00 | 79.90 ± 0.82 | 79.88 ± 0.82 |
| WiSig | BAG42 | 89.22 ± 0.89 | 79.24 ± 1.03 | 79.04 ± 0.93 |
| WiSig | PGT2 | 88.87 ± 0.97 | 79.61 ± 0.80 | 79.25 ± 0.67 |
| LoRa | 原始输入 | 94.50 ± 0.12 | 71.47 ± 0.20 | 71.43 ± 0.22 |
| LoRa | BAG42 | 95.22 ± 0.49 | 77.71 ± 0.56 | 77.68 ± 0.56 |
| LoRa | PGT2 | 95.03 ± 0.50 | 77.66 ± 0.64 | 77.65 ± 0.64 |

WiSig 采用论文原稿 residual/post_sync/noeq 的 126,000 个跨接收机样本。PGT2 比原始输入高 8.449 个百分点，比 BAG42 高 0.377 个百分点，比 DURA-LU 低 0.291 个百分点。城市低仰角准确率为 66.660%，比 DURA-LU 低 1.910 个百分点。42,000 个跨接收机及日期样本单列，PGT2 六景为 75.557%。LoRa 为 15 台未见接收机各 2,000 个全长包。PGT2 比原始输入高 6.183 个百分点，比 BAG42 低 0.047 个百分点。LoRa 暂无同条件 DURA 结果。

## 论文中如何替换

| 位置 | 建议改动 |
|---|---|
| 摘要、方法和系统图 | 使用 PAGR-Net（PGT2）。描述 LCF1 到学生的一次 4,800 步蒸馏及源域闭式校准，列明四个增益方向与裁剪。PGD0 到 PGT2 仅修改读出。部署每侧 559,019 个参数 |
| 基准协议 | 说明 WiSig 与 LoRa 的采样长度、接收机划分及评价输入。分别列出原始输入、恢复后和干净结果。三个种子的标准差来自识别器。原 20% 开发子集参与过选型，本轮为同基准全量配对复测 |
| 主表、六景图和困难场景 | 用本目录的 PGT2 行和分场景 CSV 替换原恢复器对应的数值。保留 DURA-LU 与 BAG42 的历史对照身份。WiSig 的 full 信道数据不并入原稿 residual 主表 |
| 恢复消融 | 正文优先展示阶段、固定增益、等分和互换、常量与逐包对照。仅在 WiSig 进行。正文明确为冻结读出实验。删层及训练损失实验保留独立设计 |
| 计算与时延 | 换用 PGT2 的参数、模块 MAC 和新实测记录。当前 N607 为共享负载，旧版独占或图优化的时延应保留自己的环境说明 |
| 结论与局限 | 报告相对原始输入的两侧收益，同时说明 WiSig 与 DURA-LU 的差距、LoRa 与 BAG42 的差距、个别 WiSig 发射机准确率下降。若原稿另含依赖旧恢复器的开放集、下游适应或其他测试划分，继续保留旧版本标识，另行验证后再更名 |

## LoRa 的对比方法版本

[七种方法配置、轮次和成绩](LoRa_versions.csv) · [147 行逐种子及场景记录](LoRa-selected-results.csv) · [PGT2 与历史版本逐种子成绩](../../automation_reports/CV-SincNet/20261223-phase1-pgt2-paper-wisig-lora-m20-r01/lora/main/per_seed.csv)

| 方法 | 正式配置 | 干净准确率 | 六景准确率 | 六景 Macro-F1 |
|---|---|---:|---:|---:|
| RIEI + PL | 全长 IQ，双 Adam 交替，余弦学习率，200 轮 | 57.56 ± 18.98 | 46.58 ± 14.10 | 44.40 ± 15.78 |
| DRIFT + PL | 全长 IQ，负平方距离求和，PL 权重 0.25，200 轮 | 88.42 ± 4.31 | 69.29 ± 5.86 | 70.07 ± 5.39 |
| IB-RFF + PL | FAN，第二阶段 HSIC 权重 0.04，两阶段各 200 轮 | 84.19 ± 1.28 | 49.02 ± 3.03 | 49.03 ± 3.06 |
| SDG + PL | MACNN，批量 32，对比损失权重 1 和 100，200 轮 | 87.40 ± 2.05 | 65.69 ± 1.12 | 65.58 ± 1.90 |
| Receiver-agnostic RFFI + PL | 原作者接收机对抗，52 × 126 谱图，112 轮 | 83.83 ± 2.55 | 63.57 ± 1.61 | 63.10 ± 2.06 |
| STAR | **E 版 50% 在线增强**，星地分支带限，E76 至 E100 使用推理 EMA，共 100 轮 | 92.11 ± 1.08 | 67.69 ± 0.50 | 67.33 ± 0.72 |
| PAMF | 第 18 版 full_lr_strong_sat，六段输入，星地 CE 权重 0.68，E112 | 94.50 ± 0.12 | 71.47 ± 0.20 | 71.43 ± 0.22 |

按 2026092701、2026092702、2026092703 顺序列出的实际冻结轮次见配置表。WiSig 的 Receiver-agnostic RFFI 使用监督训练，LoRa 使用普通伪标签。以上对照沿用已冻结的评测记录。

## 证据与复核

- [实验登记与原始运行路径](../../automation_reports/CV-SincNet/20261223-phase1-pgt2-paper-wisig-lora-m20-r01/report.md)和[消融矩阵](../../automation_reports/CV-SincNet/20261223-phase1-pgt2-paper-wisig-lora-m20-r01/matrix.md)给出输入、权限、版本及读出定义。新实验只运行推理和 WiSig 源域闭式校准，原始论文未覆盖。
- [逐场景对照](paired_scenes.csv)同时列出跨接收机及日期的辅助结果。[分组统计](paired_subgroups.csv)按接收机、发射机和可用日期汇总。纠错和误伤按三个种子的判决次数合计，单个包在不同场景和种子下重复出现。
- [WiSig 结果分析](../../automation_reports/CV-SincNet/20261223-phase1-pgt2-paper-wisig-lora-m20-r01/wisig_analysis.md)、[交互差值](wisig_interactions.csv)与[逐发射机阶段结果](wisig_tx_by_stage.csv)区分阶段作用、固定读出和逐包贡献。固定增益相对单位增益为 +0.960 个百分点，逐包增益在此基础上为 +0.043 个百分点，后者的接收机重采样区间覆盖 0。
- [WiSig 配对结果](../../automation_reports/CV-SincNet/20261223-phase1-pgt2-paper-wisig-lora-m20-r01/wisig/contrasts.csv)与[LoRa 配对结果](../../automation_reports/CV-SincNet/20261223-phase1-pgt2-paper-wisig-lora-m20-r01/lora/contrasts.csv)包括净纠错、配对差的样本标准差和接收机整组重采样描述区间。

两份 LaTeX 表依赖 booktabs，默认使用双栏跨栏浮动体。PDF 预览将两张表按单页展示。
