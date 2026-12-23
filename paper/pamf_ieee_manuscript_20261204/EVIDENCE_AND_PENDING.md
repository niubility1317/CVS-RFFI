# PAMF 论文数据与图表索引

本版使用 WiSig 与 LoRa 两套地面采集数据，星地传播部分来自模拟。论文以 PAMF 跨接收机识别为主，PAGR-Net 仅在冻结识别器前进行波形恢复。下列路径均相对本工程。实验编号对应本地项目的 `automation_reports/CV-SincNet/`。训练数据、逐包预测和模型权重留在原实验目录。

## 图表与方法

| 位置 | 内容 | 数据或图源 |
|---|---|---|
| 图 1，第 2 页 | 地面训练与单星接收场景 | `figures/ground_to_space_overview.svg`，取 B1 地面接收域和 S2b-1 圆筒卫星 V3。原始组件保存在 `scene_components/`，本稿的信号路径由 `build_overview.py` 标注 |
| 图 2，第 4 页 | PAMF 多分支编码器，WiSig 六分类示例 | `figures/pamf_network_selected.svg`。LoRa 对六块使用同一编码器，将 160 维特征取均值后经十分类头判决 |
| 表 I 至 III | 传播环境、WiSig 训练日程、源和目标接收机配置 | `data/data_settings.csv`、`data/receiver_id_mapping.csv`、`data/phase1_u_exposure.csv`。LoRa 采用 lora_rx5_main_v1 划分，训练池 2,800 L 和 25,200 U，另有 12,000 个源验证包 |
| 表 IV、图 3，第 6 至 7 页 | 两套数据、三个识别器种子、干净及六个模拟条件 | `data/pamf_main.csv`、`data/lora_identifiers.csv`、`data/lora_versions.csv`、`data/star_b_all_summary.csv` 和两侧 `*_main_seeds.csv`。旧汇总文件的历史方法字段只用于提取对应正式行 |
| 表 V、图 4，第 7 至 8 页 | WiSig 划分、标签和接收机数量 | `data/phase1_cross_setting.csv`、`data/phase1_source_receiver_common6.csv`、`data/star_b_all_summary.csv`。接收机数量曲线固定六台目标，区别于七台目标的主表 |
| 表 VI、图 5，第 8 至 9 页 | 架构开销及 200 轮 CE 比较 | `evidence/architecture_efficiency_report_table28.csv`、`data/report_architecture_crossrx*.csv`。沿用原卷积与矩阵模块计数，未把部分函数式运算计为零成本 |
| 表 VII，第 8 页 | 匹配参数量的纯 CE 对照 | `data/matched_ce_summary.csv`、`data/matched_ce_seeds.csv`、`data/matched_ce_groups.csv` |
| 表 VIII 至 X | 三种子结构、信道增强及半监督消融 | `data/branch_summary.csv`、`data/phase1_factorial.csv`、`data/wisig_training.csv`。LoRa 增强比较另见 `data/lora_augmentation.csv` |
| 表 XI，第 10 页 | WiSig 恢复阶段 | `data/wisig_stages.csv`、`data/wisig_stage_seeds.csv` 和 `data/wisig_main_seeds.csv`。原始接收、初始估计、观测校正、主干、最终输出。发射机和接收机差异见 `data/wisig_subgroups.csv` |

## 正式结果与边界

- 原 WiSig 三视图 PAMF 来自 `20261027-phase1-pamf-repl-shuffled-views-m16-r02`，架构比较源表来自 `20261027-phase1-pamf-paper-completion-m119-r03` 等已归档主实验。50 轮带增强的结构消融与 200 轮无增强架构对照分别报告。额外接收机 RX 24-12 的直接识别来自 `20261205-phase1-pamf-star-heldrx24-12-s2026092701-r02`。
- 参数匹配实验为 `20261213-phase1-pamf-ce-parameter-matched-m16-r01`。新增 16 次训练，与原 PAMF-CE 的 8 个配对种子比较。三种结构在 126,000 条干净跨接收机样本上分别统计。参数相近，计算量不同。接收机 1-1 上两个对照都优于 PAMF。
- LoRa 直接识别来自 `20261213-phase1-lora-five-direct-m15-r01`、`20261213-phase1-lora-pamf18-sat-m3-r02` 和 STAR E 版 50% 在线增强的三次运行。逐行编号、实际冻结轮次及训练版本见 `data/lora_identifiers.csv`。未增强对照为 `20261213-phase1-lora-pamf18-direct-m3-r01`。LoRa 采样率 1 MHz，载波 868.1 MHz，使用原生 8,192 样本包。WiSig 使用原稿 residual/post_sync/noeq 观测。
- 两个数据集使用同一 PGT2 结构和不同权重，模型来源为 `20261223-phase1-pagr-lcf-gains-wisig-lora-m96-r01`。源侧 LCF1 直接蒸馏及闭式拟合来自 `20261222-phase1-pagr-direct-wisig-lora-m144-r01`。学生训练用过冻结识别器的响应，评测阶段冻结两侧模型。外部教师只用于源侧训练。
- 主表和恢复阶段实验为 `20261223-phase1-pgt2-paper-wisig-lora-m20-r01`，执行提交 `64c79afc1658418a0939305efb37229d5184a22e`。主表使用三个识别器种子 2026092701、2026092702、2026092703，恢复器在各数据集内共享。以未舍入逐种子值计算差值。细分增益、旧版恢复器和旧压力测试保留于原始研究记录，未转写为 PGT2 结果。

## 本轮复核

- LoRa 逐接收机数据见 `data/lora_receiver_pairs.csv`。从 `paper/lora_pamf_candidate_20261213/by_receiver.csv` 仅取 PAMF 和 DRIFT 两种正式行，共 630 条，按接收机还原正确数并与主表 42 个对应模型、场景组合逐一核对。主分析对每台接收机的 2,000 包等权。分组结果另报八台 RTL 与其余七台的均值。
- 训练复核见 `data/lora_training.csv` 和 `data/lora_augmentation_pairs.csv`，来自 `20261213-phase1-lora-pamf18-sat-m3-r02` 的 training.csv 与 paired.csv。各组三个种子都训练至 112 轮，按同一源验证规则保存的模型分别在无增强组 E108 和增强组 E112。准确率与 Macro-F1 的差值在 `data/lora_augmentation.csv` 分列。
- 参数匹配对照保留模型各自的信号处理与分类头。模块计算量以调用的卷积、线性层为基础。复数卷积的权重按实部和虚部分别计数。表 VII 报告 126,000 条跨接收机记录，正文另报告同一批模型在 42,000 条接收机与日期同时变化的记录上的结果。
- 蒸馏时使用 WiSig 种子 2026092701、LoRa 种子 2026092702 的冻结识别器响应。对应实现为 `experiments/iq_joint/bindings.py` 的 `get_reader` 及 `pagr_direct_run.py` 的 `extract`。使用其余两个识别器复算直接与恢复后的六景配对差，不增加任何训练或测试样本。

## 引用与投稿前事项

沿用原稿参考文献库。WiSig 与 ORBIT 对应 `wisig`、`orbit`，LoRa 与接收机对抗模型对应 `receiver_agnostic`。架构、半监督及对照方法沿用 `memory_poly`、`signature`、`fixmatch`、`star` 等原始条目。原 19 条 DOI 元数据见 `evidence/crossref_metadata.json`。本次核对范围为文内引用、BibTeX 条目及编译输出。原稿中 STAR 采用在线优先信息，投稿前应复核最终卷期页码。作者行沿用匿名稿设置。

本次指定矩阵已完成，待返回实验为 0。接收机数量或其他划分下的恢复、恢复器重训方差和真实星载接收留作后续研究。
