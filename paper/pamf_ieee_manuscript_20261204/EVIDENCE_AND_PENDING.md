# PAMF 论文数据与图表索引

本版使用 WiSig 与 LoRa 两套地面采集数据，星地传播部分来自模拟。论文以 PAMF 跨接收机识别为主，PAGR-Net 仅在冻结识别器前进行波形恢复。下列路径均相对本工程。实验编号对应本地项目的 `automation_reports/CV-SincNet/`。训练数据、逐包预测和模型权重留在原实验目录。

## 图表与方法

| 位置 | 内容 | 数据或图源 |
|---|---|---|
| 图 1 | 地面交叉观测与星上接收场景。虚线表示可选恢复路径 | `figures/ground_to_space_overview.svg`、`scene_components/` 和 `build_overview.py` |
| 图 2 | PAMF 编码器、归一化、共享编码和包级判决 | `figures/pamf_network_selected.svg` |
| 表 I 至 IV | 传播条件、训练日程、数据划分和 LoRa 各方法的输入 | `data/data_settings.csv`、`data/receiver_id_mapping.csv`、`data/phase1_u_exposure.csv`、`data/lora_versions.csv` |
| 图 3、表 V | 表 V 的 15 个架构中，前 3 行为参数量匹配组。图 3 展示两种留出条件下的逐种子配对差 | `data/architecture_joint.csv`、`evidence/architecture_efficiency_report_table28.csv`、`data/report_architecture_crossrx*.csv`、`data/matched_ce_*.csv` |
| 表 VI 至 VIII | 分支、遍历顺序、信道增强和无标签训练 | `data/branch_summary.csv`、`data/phase1_factorial.csv`、`data/wisig_training.csv`。LoRa 增强对照见 `data/lora_augmentation*.csv` |
| 表 IX、图 4 | 直接识别和附加波形恢复，干净及六个受损条件 | `data/pamf_main.csv`、`data/lora_identifiers.csv`、`data/star_b_all_summary.csv` 和两套 `*_main_seeds.csv` |
| 表 X | LoRa 的 8 台 RTL 接收机和其余 7 台接收机 | `data/lora_receiver_pairs.csv`，先对同一台接收机的三个种子和六个受损条件取均值，再比较胜负 |
| 图 5、表 XI | WiSig 接收机、标签量和类别设置 | `data/phase1_cross_setting.csv`、`data/phase1_source_receiver_common6.csv`、`data/star_b_all_summary.csv`。接收机数量曲线固定六台目标 |
| 表 XII | WiSig 五个恢复阶段读出，同一组冻结识别器 | `data/wisig_stages.csv`、`data/wisig_stage_seeds.csv`、`data/wisig_main_seeds.csv`。发射机和接收机差异见 `data/wisig_subgroups.csv` |

## 正式结果与边界

- 原 WiSig 三视图 PAMF 来自 `20261027-phase1-pamf-repl-shuffled-views-m16-r02`，架构比较源表来自 `20261027-phase1-pamf-paper-completion-m119-r03` 等已归档主实验。50 轮带增强的结构消融与 200 轮无增强架构对照分别报告。额外接收机 RX 24-12 的直接识别来自 `20261205-phase1-pamf-star-heldrx24-12-s2026092701-r02`。
- 参数匹配实验为 `20261213-phase1-pamf-ce-parameter-matched-m16-r01`。新增 16 次训练，与原 PAMF-CE 的 8 个配对种子比较。三种结构在 126,000 条干净跨接收机样本上分别统计。参数相近，计算量不同。接收机 1-1 上两个对照都优于 PAMF。
- LoRa 直接识别来自 `20261213-phase1-lora-five-direct-m15-r01`、`20261213-phase1-lora-pamf18-sat-m3-r02` 和 STAR 50% 在线增强的三次运行。逐行编号、实际冻结轮次及训练版本见 `data/lora_identifiers.csv`。未增强对照为 `20261213-phase1-lora-pamf18-direct-m3-r01`。LoRa 采样率 1 MHz，载波 868.1 MHz，使用原生 8,192 样本包。WiSig 使用原稿 residual/post_sync/noeq 观测。
- 两个数据集使用同一 PAGR-Net 结构和各自的权重。蒸馏时使用冻结识别器的响应，评测时固定两侧模型。教师只用于源侧训练。主表与恢复阶段实验对应执行提交 `64c79afc1658418a0939305efb37229d5184a22e`。三个种子为 2026092701、2026092702、2026092703。每个数据集共用一个恢复器，差值由未舍入结果计算。

## 可选补充材料与实现

正文可单独编译和阅读。补充材料保留仿真细节、训练损失和复现参数。

- S-I 给出可见性、传播、多径及接收模拟。依据项目 `leo_practical` 的时变实现和 WiSig 短窗快照实现。几何和接收参数为仿真假设。
- S-II 对应 LoRa 的 `clean_aperture.py`、`physical.py` 和六块输入处理，以及 WiSig 的 `cvs_reference_identity/model.py` 和 `standard_ce_baselines/sigtime.py`。正文对照 Fu 等人 2024 年论文的式（14）至（18）及（23），区分系数比值和局部响应序列。
- S-III 的配对、对比和外推损失对应 `cric_dura_comparison/t1_model.py`、`f_model.py`、`pamf_ssl_research/hard_pl_objective.py` 等实现。
- S-IV 的学生训练与增益拟合对应 `iq_joint/pagr_direct.py`、`btl1_residual.py`、`btl1_adaptive.py`。校准阶段拟合四个方向上的教师残差，部署公式另行施加增益限制。

## 本轮复核

- LoRa 逐接收机数据见 `data/lora_receiver_pairs.csv`。从 `paper/lora_pamf_candidate_20261213/by_receiver.csv` 仅取 PAMF 和 DRIFT 两种正式行，共 630 条，按接收机还原正确数并与主表 42 个对应模型、场景组合逐一核对。主分析对每台接收机的 2,000 包等权。分组结果另报八台 RTL 与其余七台的均值。
- 训练复核见 `data/lora_training.csv` 和 `data/lora_augmentation_pairs.csv`，来自 `20261213-phase1-lora-pamf18-sat-m3-r02` 的 training.csv 与 paired.csv。各组三个种子都训练至 112 轮，按同一源验证规则保存的模型分别在无增强组 E108 和增强组 E112。准确率与 Macro-F1 的差值在 `data/lora_augmentation.csv` 分列。
- 参数匹配对照保留模型各自的信号处理与分类头。模块计算量以调用的卷积、线性层为基础。复数卷积的权重按实部和虚部分别计数。表 V 报告 126,000 条跨接收机记录的结果。图 3 比较这一划分与 42,000 条接收机及日期联合留出记录上的配对差值。
- 蒸馏时使用 WiSig 种子 2026092701、LoRa 种子 2026092702 的冻结识别器响应。对应实现为 `experiments/iq_joint/bindings.py` 的 `get_reader` 及 `pagr_direct_run.py` 的 `extract`。使用其余两个识别器复算直接与恢复后的六景配对差，不增加任何训练或测试样本。

## 引用与投稿前事项

原稿参考文献库已补入综合信道模型和梯度投影相关文献。WiSig 与 ORBIT 对应 `wisig`、`orbit`，LoRa 与接收机对抗模型对应 `receiver_agnostic`。架构、半监督及对照方法沿用 `memory_poly`、`signature`、`fixmatch`、`star` 等原始条目。原 19 条 DOI 元数据见 `evidence/crossref_metadata.json`。本次核对范围为文内引用、BibTeX 条目及编译输出。原稿中 STAR 采用在线优先信息，投稿前应复核最终卷期页码。作者行沿用匿名稿设置。

本次使用归档结果重算统计，无新增训练。接收机数量或其他划分下的恢复、恢复器重训方差和真实星载接收留作后续研究。
