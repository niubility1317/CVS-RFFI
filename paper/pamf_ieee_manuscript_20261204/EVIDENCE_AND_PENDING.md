# 论文证据、图表与待补清单

本目录是英文 IEEE 期刊论文工作稿。正文中的实验口径以此清单所列正式记录及本目录 data 文件夹的对应汇总为准。原始地面 IQ、模型权重和逐样本预测未复制到工程。

## 核心方法证据

| 论文内容 | 主要依据 |
|---|---|
| 科学场景、源／目标权限、地面 IQ 与模拟星地信道的区别 | E:/type10-7/docs/PROJECT_PROTOCOL.md，尤其第 2–4 节及 2026-10-10 最终测试范围更新 |
| PAMF 当前三视图、四种训练方式及 E50 日程 | E:/type10-7/docs/PAMF_METHOD_DEFINITION_20261027.md；E:/type10-7/configs/pamf_current_method.json；E:/type10-7/configs/pamf_ssl_trisigtime.json |
| 各层尺寸、28 维局部描述、336→160 融合、参数和种子 | E:/type10-7/automation_reports/CV-SincNet/20261027-phase1-pamf-repl-shuffled-views-m16-r02/results_analysis.md |
| 无标签配对、外推和完整 L 梯度保护 | E:/type10-7/experiments/pamf_ssl_research/hard_pl_receiver_extrapolation.py；E:/type10-7/experiments/pamf_ssl_research/u_gradprotect_objective.py；上述 SSL 配置 |
| DURA 作用算子、两阶段先验、四次 CG、训练目标和推理预算 | E:/type10-7/docs/DURA_V1.md；E:/type10-7/experiments/pamf_stage2_inference/frozen_version.json |
| 圆度、PA 输入和局部路径 | E:/type10-7/code/worktrees/standard_ce_baselines_20261010/experiments/adv3b02_xuc/code/model.py、E:/type10-7/experiments/cvs_reference_identity/model.py。局部路径的遍历及面积定义另参照 E:/type10-7/experiments/cric_dura_comparison/supervised_physics.py 和 E:/type10-7/experiments/standard_ce_baselines/sigtime.py。 |
| 信道与恢复算子 | E:/type10-7/code/leo_practical/channel.py、E:/type10-7/experiments/pamf_action_restore/operators.py、E:/type10-7/experiments/pamf_r65_four_route/stage_polyphase.py 和同目录 design.py。两个阶段共享接收算子和窗口方差，先验使用粗估计、归一化反投影残差和缩放的对数方差。 |
| Main split DURA-LU 的模型身份和执行路径 | E:/type10-7/outputs/01a178ea-7011-7fa3-8a1f-64c15b215104/pamf_paper_results_20261028/tables/DURA_contract_audit.csv：Main split 的 LU 行指向 R69 stage2/native_map_prior/final.pt，与 DURA v1.0 权重相同；三个识别器种子共享一个恢复器。论文主结果使用已有恢复 IQ 缓存。2026-12-04 只读核对 N607 的缓存完成记录、预测配置、r04 调度状态和执行代码：该缓存由 `InferenceEngine(model, reuse=True, graph=True, native=False)` 生成，输出为 FP32。关键证据见 evidence/dura_lu_cache_route.json 和同目录原始 JSON。旧 F50 的时延保留原识别器身份。 |

## 主要结果与正式实验

| 论文位置及口径 | 来源与核对要点 |
|---|---|
| 主比较：七种识别器，Main split，cross-RX，clean 和六景 | data/star_b_all_summary.csv 和 data/star_b_method_columns.csv，取 setting=F0、population=cross_rx、route=raw，每方法三个识别器种子。来源为 N607 runs/20261127-phase1-star-b-practical-m57-r01/tables/summary.csv 和 eight_method_columns.csv。论文显示的 STAR 对应源数据中的 `STAR-RFFI B` 配方。 |
| STAR 的逐种子统计 | data/star_b_per_seed.csv，同一 N607 run 的 paired_star_per_seed.csv；verify_results.py 从 B 组三行逐种子值复算其六景均值和样本 SD。 |
| STAR 补充矩阵状态 | **VERIFIED**：2026-12-04 只读取得 N607 的 tables/complete.json 与 paired_complete.json；见 evidence/star_b_complete.json 和 evidence/star_b_paired_complete.json。状态 ANALYZED，35 个设置、缺失行数 0、2,024 个配对单元。用户提供的 r3 报告中“37/57 行”为 2026-11-27 19:42 的较早快照。 |
| Main split PAMF、Sup、PL、DURA 配对和双跨结果 | E:/type10-7/docs/reports/pamf_paper_results_20261028/report.md 第 3–4 节及 main_split_summary.csv；正式 run E:/type10-7/automation_reports/CV-SincNet/20261027-phase1-pamf-paper-completion-m119-r03/report.md，最终记录为 369/369 阶段完成。 |
| 结构消融表和逐景变化图：E50 纯 CE 与完整 SSL 两层结构消融 | 本工程 data/branch_summary.csv、data/branch_scenes.csv；筛选自 E:/type10-7/outputs/01a178ea-7011-7fa3-8a1f-64c15b215104/pamf_paper_results_20261028/tables/03_two_layer_structure_ablation.csv。基准分别为自然序 CE 全结构和固定重排完整 SSL 全结构；去 SIG-TIME 的 SSL 行没有可执行重排的路径。 |
| PAMF 与 Main split DURA-LU 配对图 | data/scene_summary.csv；筛选自同一正式结果包的 tables/12_seven_scenes.csv，cross-RX、每景 126,000 条、三个识别器种子、一个共享恢复器。 |
| Main split 低仰角城区逐发射机召回 | data/low_urban_per_class.csv，由正式结果包 tables/18_per_class_metrics.csv.gz 中完整方法、cross-RX、三种子和两条读出筛选得到36行；每类每种子21000条，同一恢复器。原始逐类召回和支持数均保留，表中SD按种子计算。 |
| E200 纯 CE 架构比较 | 用户提供的域泛化报告 Fig. 10 原图；本工程 data/report_architecture_crossrx.csv 和 data/report_architecture_crossrx_seeds.csv 记录 cross-RX、clean、每种子126,000条的均值、SD及逐种子值。图中为三视图 PAMF 和12个通用架构，训练预算及数据口径与 E50 结构消融分开。 |
| 架构参数、权重存储与已计数运算 | 用户提供的域泛化报告 Table 28，完整数据提取于 evidence/architecture_efficiency_report_table28.csv；参数与上述架构逐种子汇总交叉核对，DURA 参数由 E:/type10-7/experiments/pamf_stage2_inference/frozen_version.json 核对。运算计数只覆盖部分卷积和矩阵运算，FP32存储按参数数×4字节换算。 |
| 固定样本预算的源接收机对照 | 用户提供的域泛化报告 Table 22 及其设置说明；data/star_b_all_summary.csv 中 receivers1-group1 至 receivers6-group1 的 cross_rx、raw、six_practical_mean 结果。每组 L/U/V 分别为 1,080/10,800/1,080 条，1 至 5 个源接收机各有 3 个组合，6 个源接收机有 1 个组合；使用单个模型种子，在共同 6 个目标接收机上评价，按组合等权平均。 |
| 接收机实际标识与划分 | data/data_settings.csv 中的零基索引，通过 data/receiver_id_mapping.csv 映射为 WiSig 接收机实际标识；两套映射分别来自 E:/type10-7/local_artifacts/phase1_pamf_dg_design_20261019/rx_day_metadata.json 和 E:/type10-7/local_artifacts/phase1_external_dg_20261019/manyrx_metadata.json。两套数据集的索引不得混用。 |
| Practical 星地信道 | E:/type10-7/experiments/cvs_sixscene_eval/views.py、E:/type10-7/code/leo_practical/channel.py 和 residual.py。主评测为 post-sync、无新增均衡、25 MHz、2.45 GHz、600 km、30 dB 参考噪声；地面原接收 IQ 中的信道与噪声仍存在。 |
| DURA 新随机实现、频偏和 Rayleigh 压力 | E:/type10-7/automation_reports/CV-SincNet/20261124-phase1-pamf-dura-advisor-s2026092701-r01/report.md、scores.csv；本工程 data/dura_stress_overall.csv。单识别器种子、单恢复器、每条件 3,072 条配对 cross-RX 样本；Rayleigh 的直接／恢复准确率分别为 37.30%／26.17%。 |
| DURA 结构与中间输出 | E:/type10-7/automation_reports/CV-SincNet/20261204-phase1-dura-full-cohort-m3-r01/report.md；本工程 evidence/supplement_dura_cohort_3seeds.json。两个目标人群、七个视图和三个识别器种子评分完成；cross-RX 每视图126,000条，三个识别器共用原恢复器。内部粗估计、单阶段和完整输出属于同一DURA；CoarseOnly为独立训练。 |
| 匹配训练控制与恢复 | E:/type10-7/outputs/01a178ea-7011-7fa3-8a1f-64c15b215104/pamf_paper_results_20261028/tables/07_U_permission.csv；本工程 evidence/supplement_permission.csv。同排列监督与完整PAMF共享固定排列，普通PL使用自然序；三种识别器共享用源L＋U波形训练的DURA-LU。 |
| 同源留出RX 24-12 | E:/type10-7/automation_reports/CV-SincNet/20261205-phase1-pamf-star-heldrx24-12-s2026092701-r02/report.md、summary.json、scores.csv；本工程 evidence/supplement_heldrx24_summary.json、supplement_heldrx24_scores.csv。单识别器种子、单恢复器、20,216条记录；14-10类21条；逐TX宏准确率与样本加权准确率分列。报告中STAR为A组变体，论文遵照用户要求仅采用B组，因此此留出比较仅列PAMF及PAMF+DURA。 |
| 四次新模拟实现 | E:/type10-7/automation_reports/CV-SincNet/20261204-phase1-dura-channel-repeats-m2-r01/report.md 和 20261204-phase1-dura-channel-extra-m2-r01/report.md；本工程 evidence/supplement_channel_02_03.json、supplement_channel_04_05.json。固定一个识别器、一个恢复器和每视图3,072条物理记录，改变模拟接收机配置及逐包信道；各次不是独立采集或独立模型训练。 |
| 1% 训练标签配置 | E:/type10-7/docs/reports/pamf_paper_results_20261028/report.md 和对应结果包 tables/09_label_fraction.csv、tables/all_overall_per_seed.csv；正式运行 E:/type10-7/automation_reports/CV-SincNet/20261027-phase1-pamf-paper-completion-m119-r03/report.md 中 labeled_1pct-factorial-ssl-full-permuted 三种子、E50、cross-RX。原始 clean 均值 83.1524%，六景均值 69.8635%，验证集另有 27,000 条。20261125 的独立 E20 配置属于另一项实验，未作为本表该行的来源。 |
| Phase1 扩展矩阵与训练机制 | data/data_settings.csv记录源／目标接收机和L/U/V数量；data/phase1_cross_setting.csv（正式表01）、data/phase1_source_receiver_common6.csv（正式表08）、data/phase1_restoration_setting.csv（正式表01和08的恢复结果）、data/phase1_factorial.csv（正式表02）、data/phase1_architecture_e200.csv（正式表15）及data/phase1_u_exposure.csv（正式表17）。监督PAMF增强前后未舍入均值分别为43.482275%和71.285979%，差为27.80个百分点；表中两位展示值之差为27.81。完整表来源为 E:/type10-7/outputs/01a178ea-7011-7fa3-8a1f-64c15b215104/pamf_paper_results_20261028/tables；五源共同目标和七目标 Main split 分开。 |
| 参数和历史时延 | E:/type10-7/experiments/pamf_stage2_inference/frozen_version.json；E:/type10-7/automation_reports/CV-SincNet/20261021-phase1-restoration-stage2-graph-s2026092701-r01/report.md；后一项当前 PAMF 压力测试时延来自 20261124 run 的报告。历史 4.532 ms 是 F50＋DURA，13.35 ms 是另一共享 GPU 测量。 |

运行 python verify_results.py 可检查 93 项表格与正文相关的数值、种子数和样本数。verify_phase1_expansion.py 核对424项结果及接收机映射、架构图的逐种子统计，另核对12项STAR设置及84项干净数据结果；verify_supplement_results.py 核对新增补充实验与源数据。这些检查补充上述实验身份与模型配置核对。

引言与结果部分的结构参考 [IEEE Author Center 论文结构指南](https://journals.ieeeauthorcenter.ieee.org/create-your-ieee-journal-article/create-the-text-of-your-article/structure-your-article/)，并对照相关领域论文；具体实验判断仍以本工程数据和上表所列原始记录为依据。

源方法实现及训练轨迹的详细配置以`configs/pamf_ssl_trisigtime.json`和对应run的`resolved_config.json`、各段实际训练日志为准。完整PAMF的原生有标签As增强槽与额外拼接增强属于不同路径；后者在Main split主方法中关闭。参考响应、融合、无标签损失和DURA求解的细节分别可追溯到上表列出的项目代码与方法文档。

## 图表和资源

| 文件 | 论文位置 | 来源及处理 |
|---|---|---|
| figures/ground_to_space_overview.pdf、.svg、.png | Fig. 1，天基跨接收机识别与地面训练 | (a) 新绘的星地场景采用生成式插画底图（1586 × 992），叠加可编辑标注和两条传播路径。卫星表示部署设想，测试使用地面 WiSig 记录和模拟失真。(b) 与 (c) 沿用原图的接收机与发射机矩阵、样本波形、PAMF 半监督路径及 DURA 成对训练图元。矩阵各列仅示意发射机分组，虚线样本的身份对训练隐藏。配对规则见式（7），恢复目标见第 IV-B 节。SVG 为完整源文件，build_overview.py 导出 PDF 和 PNG。 |
| figures/pamf_network_selected.pdf、.svg | Fig. 2，PAMF 结构 | 以项目原 PAMF-network-final-4x-joint-fusion.svg 为基础，按式（6）补全分支特征、门控向量和融合向量。当前 SVG 为编辑源，build_network_figures.py 导出 PDF 和 PNG。 |
| figures/dura_network_selected.pdf、.svg | Fig. 3，DURA | 沿用用户指定的 DURA-B2-Compact-4x.svg。按式（10）和式（11）区分滤波抽头、主与镜像系数向量、窗口方差、算子和伴随。底部单行说明使用正文定义的归一化和对数方差记号。 |
| figures/report_conditions.pdf | Fig. 4，逐景比较 | 参考用户报告 Fig. 2；依据 data/star_b_method_columns.csv 以 build_report_figures.py 重绘。STAR 使用完成后的 B 组结果。 |
| figures/report_source_receivers.pdf | Fig. 5，源接收机数量 | 参考报告 Fig. 7；依据 data/star_b_all_summary.csv 与 data/phase1_restoration_setting.csv 重绘，STAR 使用 B 组结果。五源采用共同六目标接收机口径。 |
| figures/seven_scenes.pdf | Fig. 6，直接与 DURA 配对 | data/scene_summary.csv，由 build_figures.py 重绘；误差棒为三个识别器种子的样本 SD。 |
| figures/report_restoration_transfer.pdf | Fig. 7，跨识别器恢复 | 参考报告 Fig. 3；依据 data/star_b_method_columns.csv 重绘，STAR 使用 B 组结果。 |
| figures/report_architecture_comparison_en.pdf | Fig. 8，网络架构对比 | 基于用户提供的域泛化报告 Fig. 10 原图翻译标注，补全一维／二维名称并标出82.05%、75.05%；保留原数据点、误差线及坐标。原图 SHA-256 为 13486449ad35f3633bedf85fb8734d1490cc43ae845503f361419b2c6743d70a，统计口径由配套逐种子数据核验，改图脚本为 revise_architecture_comparison.py。 |
| 主比较表和分支消融表 | 正文主结果和分支消融 | 分别对应 data/star_b_all_summary.csv 和 data/branch_summary.csv。 |

架构比较图以报告原图为基础翻译标注并导出PDF；其余数值图为PDF。原始汇总和绘图脚本随工程提供。正文中由图替代的两张明细表保存在 evidence/report_figure_source_tables.tex，供数值核验。

## 参考文献核验

references.bib 有27条文献记录，其中22条带DOI。evidence/crossref_metadata.json 保存原19条DOI的Crossref元数据；新增功放非线性记忆工作对照[IEEE论文摘要](https://xplorestaging.ieee.org/document/10430094/)及[IEEE Communications Society期刊目录](https://www.comsoc.org/system/files/2024-05/Publications_Contents_Digest_2024_Apr.pdf)。跨接收机无源适应、少标签识别与类条件对齐文献对照出版方或作者原始页面。本轮补充的射频半监督研究对照[一致性正则化作者稿](https://arxiv.org/abs/2304.14795)和[度量对抗训练作者稿](https://arxiv.org/abs/2211.15379)，EMA背景对照[Mean Teacher会议论文](https://proceedings.neurips.cc/paper/2017/hash/68053af2923e00204c3ca7c6a3150cf7-Abstract.html)。

主要原始页面包括 [WiSig 及其数据集引用要求](https://cores.ee.ucla.edu/wisig/license/)、[RIEI 的 IEEE 记录](https://ieeexplore.ieee.org/document/10742098/)、[SDG 的 IEEE 记录](https://ieeexplore.ieee.org/document/10847785/)、[STAR-RFFI 的作者机构记录](https://research.unsw.edu.au/people/professor-wei-zhang/publications?type=journalarticles)、[FixMatch 会议页面](https://proceedings.neurips.cc/paper_files/paper/2020/hash/06964dce9addb1c5cb5d6e3d9838f733-Abstract.html)、[MixStyle 会议论文](https://openreview.net/forum?id=6xHJ37MVxxp)、[签名方法正式书章](https://link.springer.com/chapter/10.1007/978-3-031-97239-3_1)和 [3GPP TR 38.811](https://portal.3gpp.org/desktopmodules/Specifications/SpecificationDetails.aspx?specificationId=3234)。签名方法书章的正式书籍年份为 2026，首次在线日期为 2025；STAR-RFFI 当前按 2026 early access 著录，尚无已核实的卷、期及最终页码，未用 Crossref 的 1-1 占位页码。

**Citation verification required — STAR-RFFI final issue and page range:** 投稿前查询 DOI 10.1109/JIOT.2026.3751297 的最终卷、期和页码；不影响当前 early-access 引用。

## 正式结果与投稿信息待补

1. **作者信息与投稿声明：** main.tex 作者位置保留占位；请以正式名单补充作者、单位、通讯作者、基金及其他期刊要求的信息。
2. **当前纳入的正式结果：** Main split、两层消融、DURA 配对、压力测试和 STAR-B 57 行矩阵均有已完成的汇总。原报告中的 STAR 待评分位置已按完成后的只读结果更新。项目其他正在运行或未指定的实验未纳入本稿，也未因写作启动训练、预测或评分。
3. **部署评估：** 星载实测波形、目标处理器延迟、峰值工作内存和能耗尚无本稿对应正式结果；对应正文为 Experimental Results、Discussion 和 Conclusion。当前保留研究方向，不填推测数字。
4. **统计结论：** 正文使用描述性均值和样本 SD。若未来需要配对检验、置信区间或多重比较校正，应以实际逐种子配对数据重算并同步表格、图注和正文；本稿不预填此类结果。
5. **独立恢复器重训：** 2026-12-05 09:11（香港时间）远端只读核查：两条恢复器谱系已完成源训练，第一条仅有两个识别器配对行完成评分；六个配对行的完整汇总尚未生成。第三条谱系等待资源。未完成的配对汇总未写入论文；后续以正式产物读回为准。
6. **对比方法统一训练设置：** 当前正式汇总中的 STAR B 使用0.90伪标签阈值，Receiver-agnostic使用监督训练；RIEI、DRIFT、IB-RFF和SDG使用0.95伪标签阈值。均有信道增强，但具体配置并非完全相同。尚未找到覆盖论文相同WiSig设置并完成评分的统一0.95伪标签结果；后续须以匹配的正式结果替换，并同步全部图表和正文。

## 已吸收的导师修改标准

已读取 thread://01a118bb-e01b-76b2-9c39-d5476d87d783?hostId=local 与 thread://01a11a7c-43ea-72f2-884d-10af797571bd?hostId=local 的相关对话。沿用的标准包括区分不同实验口径、以逐行数据支持配对统计、图表与正文同步、区分在线发表与正式期刊信息、分散放置相关引用以及检查编译后排版。旧论文的数值和特定审稿意见未转作本论文结果。
