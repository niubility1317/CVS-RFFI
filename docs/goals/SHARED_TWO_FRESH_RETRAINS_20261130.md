# 两套共同融合方案的新种子重训和正式测试

2026-11-30，用户要求从昨晚以来的研发版本中挑选两套，分别在 LoRa 和 WiSig 重新训练并正式测试。此前完整目标和多个开发包已曝光，本轮属于开发性正式评估；当前两套候选的原训练或双侧正式评分尚在运行，不以其未完成结果选权重或声称最佳。

## 候选及训练

两套均是两数据集共用同一恢复结构、各数据集独立从随机或恒等初值训练，模型、模拟、抽样种子分别为 2026113019、2026113020、2026113021；冻结固定末步，不以源域或目标分数选 checkpoint。LoRa 为 8192 点、WiSig 为 256 点。

1. `extended`：`ScratchRelaxedDuraRealGain`，粗恢复、信道作用和噪声估计、三次物理 MAP 展开及逐包松弛，加相位对齐的正实频率增益；每侧 36000 步，LoRa batch 4、WiSig batch 16。
2. `innovation`：`SharedInnovationDura`，同一物理恢复骨架，对逐包接收与恢复差值施加有界逐频实增益；每侧 10000 步，LoRa batch 2、WiSig batch 16。

选择依据是两者共享完整骨架，覆盖全恢复谱增益和残差信息增益两种可证伪机制；已有松弛 MAP 完整双侧结果及 LoRa 蒸馏结果均低于对照，不能据此保证新轮改善。两套旧版在新轮开始前已有其他独立训练和测试进程，全部保留。两数据集均使用各自合法源 U 通用模拟配对、用户授权冻结识别器及默认头，LoRa 波形教师为同契约原生实增益，WiSig 为目标访问前源选 R17。隐藏 U TX 真值，禁用源 V、目标和统计训练；教师不参与部署。教师祖先和旧版资格详见 `SHARED_FUSION_TEACHER_LINEAGE_20261130.md` 与 `SHARED_WISIG_TEACHER_ELIGIBILITY_20261130.md`。

## 预测和评分

固定每数据集原登记物理样本和观察链：LoRa 15 RX、30000 包；WiSig 168000 包（cross_rx 126000、cross_both 42000）。各自冻结默认识别器和原分类头，完整 clean、high、mid、low_suburban、high_urban、mid_urban、low_urban；复用同包固定直通、R17、实增益及 DURA 对照。所有候选与匹配对照预测固定后才由独立 truth-side 评分，报告逐景、六景等权、低城区、clean、同包改对／改错、配对区间、RX/TX/day 和训练及推理成本；缺项和负结果保留。已有历史目标曝光，结果解释不作未曝光确认集。

测试登记核查覆盖现用 LoRa W24 E104 和 WiSig F0 默认头。LoRa 全部 30,000 个 Full 物理包均已有原默认头历史评分。WiSig 的 `cross_rx`、`cross_both` 也均已有同合同历史评分。登记中未发现同时满足同默认头、同观察条件、物理包互斥、未曝光及具备匹配对照的预留集。排除本任务开发包的读数仍保留历史曝光背景。 [LoRa 历史评分](../analysis/LORA_W24_OUTER_OBJECTIVE_FORMAL_20261126.md) · [WiSig F0 历史评分](../PAMF_METHOD_DEFINITION_20261027.md)

## 执行和停止

入口 `python -m experiments.pamf_lora_main.shared_retrain_pair publish`，每个 variant 分别发布 `train`、`formal`、`score`，使用本仓库实际提交、`E:/type10-7/local_artifacts/20261129-phase1-shared-scratch-relaxed-s2026112967-r01/context.json` 和 `E:/type10-7/tools/n607_ssh_config`。各独立 run/release 根命名 `20261130-phase1-shared-{variant}-fresh-{train|formal|score}-s2026113019-r01`；LoRa 本地独立评分使用单独目录及 watcher。实际 commit、命令、N607 路径、PID 和日志由发布产物与实验登记记录。

N607 FP32、TF32 off，extended 使用 GPU 1/2，innovation 使用 GPU 3/6；每 run 每卡一 worker，启动各卡至少空闲 8192 MiB，保护其他 owner。真实 checkpoint 和合法源 U 的首步 no-query 正反向检查通过即继续；训练最后保存 `model.pt` 和 `fit.json`，正式预测完成后固定预测矩阵。数据或来源不符、输出碰撞、非有限损失／梯度、违法目标访问、无法形成合法预测等系统性错误只停止本 run 对应部分并保留产物；低准确率不触发停止或重跑。

每套训练冻结后单独测量 `20261130-phase1-shared-{variant}-fresh-latency-s2026113019-r01`，仅用各自合法源 U：先核对 batch 1 与 batch 2 的预测，再在 GPU 0/5 可用卡上预热 10 次、同步测量 100 次 batch 1 恢复加冻结默认头，记录平均、中位、P95、设备及共享负载；不读取目标或真值。测时启动入口为 `experiments.pamf_lora_main.shared_fresh_latency`，单独 release 和 output 根。

## 评分控制器技术修正

预登记要求两套候选和匹配对照的全部预测固定后才连接真值。已启动的原评分等待器仅等待本候选两侧，因此在两个候选完成时间不同的情况下可能提前连接真值。核查时两个候选都仍在源训练，原评分器和本地等待器均未读取真值。保留原输出并仅停止本轮精确归属的两个远端评分等待器及其本地评分／报告等待器；训练、预测及时延进程继续。替代评分 run 为 `20261130-phase1-shared-{variant}-fresh-scorebarrier-s2026113019-r02`，使用 `experiments.pamf_lora_main.shared_fresh_score_barrier`。远端 WiSig 和本地 LoRa 评分均先等待 extended、innovation 两个正式 run 的双数据集七景预测及同包对照全冻结，任一失败则不连接真值；随后沿用独立评分实现。新输出与报告根独立，原未评分根不覆盖，模型、权重、测试样本、信道、预测和对照均不变。

## innovation 正式预测显卡改派

innovation 双侧源训练已固定末步。原正式 run `20261130-phase1-shared-innovation-fresh-formal-s2026113019-r01` 等待预登记 GPU 3/6：GPU 3 被其他健康任务占用，空闲显存持续低于 8192 MiB，而 GPU 6、7 当前均达到门槛。按用户要求及时启动，保留尚未开始预测的原 run，在独立根 `20261130-phase1-shared-innovation-fresh-formal-s2026113019-r02` 使用 GPU 6/7 重发同一冻结权重、样本、信道、对照和七景矩阵。启动前核实旧 dispatcher 仍为 WAIT_REGISTERED_GPUS 且未读真值，精确停止本 run 的等待进程；不停止其他 owner。新 run 沿用首步真实 checkpoint 源 U no-query smoke、每卡一个本 run worker、8192 MiB 门槛及原技术失败停止规则。

由于 innovation 预测根改变，将旧的两套 `scorebarrier ... r02` 等待器保留为未评分历史，替换为两套 `scorebarrier ... r03`，以及对应的独立本地 LoRa 评分和报告等待器。r03 同时等待 innovation 正式 r02 和 extended 正式 r01 的全部双侧预测固定后才接真值；旧等待器停止前再次核实真值未读取。重发 commit、命令、环境、PID、GPU、日志及评分根记录在各 run 登记和发布产物中。目标历史曝光及结果解释范围不变。

## 两套候选的直接同包比较

`20261130-phase1-shared-fresh-headtohead-s2026113019-r01` 复用两套正式冻结预测和四份独立评分。上述两套 r03 的 LoRa 与 WiSig 评分均完成后，分别在本地与 N607 的原独立评分侧追加 CPU 配对分析。LoRa 沿用固定接收机和包顺序，WiSig 按两个 split 核对物理 ID 的顺序。比较方向固定为 Extended 减 Innovation。两套各景整数正确数与原独立评分对账后，报告全量和排除本任务开发包的子集、逐场景改对／改错／净值、95% 接收机分层包配对区间，以及逐 RX／TX／可用日期的差异。身份、覆盖、对照行、物理顺序或正确数出现不一致时停止受影响分析并保留证据。入口为 `experiments.pamf_lora_main.shared_fresh_pair_compare`，每数据集写入独立 `scores.json` 与 `report.md`。本次配对沿用已有历史曝光背景和已固定权重。

## 信道作用与噪声方差诊断

已完成的从头训练版本在低城区损失最大。训练约束形如恢复输出波形与冻结教师的识别结果，信道作用和噪声方差的估计可以与多次求解先验共同变化。为区分估计误差和较大恢复改动带来的伤害，`20261130-phase1-shared-source-action-diagnostic-s2026113091-r01` 固定使用已冻结的较早 Innovation R17（模型种子 2026112979）。每个数据集抽取其合法源 U 的 128 个包，抽样与通用模拟种子固定为 2026113091、2026113092，使用 clean 和模拟低信噪比（至多 0 dB）。

固定四路读出为各数据集合规波形教师、原学生、仅诊断推理时代入本次通用模拟已知作用和方差的同一冻结学生，以及波形教师加 25% 的学生相对波形教师残差。冻结识别器及默认头以 clean 置信度 0.95 生成伪标签。报告覆盖、相对波形教师的伪标签改对／改错和分类间隔。仅做源 U 无梯度诊断，U 的真实 TX、源 V、目标和既有 practical 精确分量保持隔离。正式训练、推理和评分继续原登记，诊断只用于解释可能的机制。入口为 `experiments.pamf_lora_main.shared_source_action_diagnostic`，独立 N607 输出根、单卡依次处理两侧，数据或合同错误、非有限输出和执行失败按登记停止并保存已有证据。

N607 两侧读出已完成。LoRa 的 31 个低信噪比源模拟包中有 30 个满足伪标签置信度，WiSig 为 20/20。表中数值为默认头与同包 clean 伪标签一致的包数。

| 数据集与范围 | 波形教师 | 原学生 | 代入已知作用与方差 | 教师加 25% 学生残差 |
|---|---:|---:|---:|---:|
| LoRa clean（122 包） | 122 | 121 | 122 | 122 |
| LoRa 低信噪比（30 包） | 14 | 7 | 6 | 11 |
| WiSig clean（126 包） | 126 | 126 | 126 | 126 |
| WiSig 低信噪比（20 包） | 4 | 8 | 2 | 4 |

代入模拟器已知作用和方差后，已冻结学生的两侧低信噪比读数均下降。这组小样本结果削弱了单独替换估计器即可改善的假设，估计器与先验的共同适配仍待验证。固定 25% 残差在 LoRa 将相对教师的改错从 12 包降至 6 包，改对从 5 包降至 3 包，仍净少 3 包。在 WiSig，原学生相对教师改对 5 包、改错 1 包，固定残差两项均为 0。后续方法需同时验证保留实际有益的恢复和保护教师已正确识别的包。 [LoRa 源诊断](E:/type10-7/local_artifacts/20261130-phase1-shared-source-action-diagnostic-s2026113091-r01/evidence/lora.json) · [WiSig 源诊断](E:/type10-7/local_artifacts/20261130-phase1-shared-source-action-diagnostic-s2026113091-r01/evidence/wisig.json)

## 展开阶段互补性开发测试

`20261130-phase1-shared-trajectory-pilot-s2026112979-r01` 固定较早已从头训练且正式评分的 Innovation R17。共同网络一次前向提供直通、粗恢复、三次 MAP 展开和最终相位对齐实增益及松弛求解的实际 IQ。两数据集均使用原冻结识别器及默认头。诊断检查不同阶段能否修复不同物理包，并统计较强匹配对照正确而所有内部阶段均误判的包。

仅复用难包联合恢复小筛查已曝光的 clean、低城区和四条已冻结对照。LoRa 为 `b200_2` 固定盲位置 200 至 399 的 200 包，按绝对位置沿用信道种子。WiSig 复用固定 2,000 包 `cross_rx` 盲池，独立评分侧连接真值后核对接收机 `1-1` 的 259 包。预测侧不读取真值，双侧矩阵及 ID 均固定后才分别由本地和 N607 CPU 独立评分。该诊断无新增目标物理包，无权重更新、门槛拟合或输出选择训练。

报告每个阶段相对匹配对照和最终输出的改对、改错、净变化及物理包配对区间。任一阶段能判对的包数作为事后上限。固定参照为 LoRa 实增益、WiSig R17，事后上限的预登记可行性检查为 clean 净损失至多 2 包，低城区两个固定半区的净增加分别至少为 LoRa 各 1 包、WiSig 各 2 包。该上限衡量冻结结构留下的空间。实际模型的收益仍需固定推理规则并在相应目标矩阵验证。数据或权重身份、盲顺序、对照、双侧冻结状态不符和执行失败按技术停止规则处理。 [原开发测试登记](SHARED_DURA_REALGAIN_RESEARCH_20261128.md)

双侧预测已冻结并通过原直通读数核对，独立 CPU 评分完成。两侧低城区的事后上限均未达到固定参照，clean 均满足损失上限。

| 数据集 | 低城区最终输出 | 事后上限 | 固定参照 | 改对／改错 | 半区净值 | 净值的 95% 配对区间（包） |
|---|---:|---:|---:|---:|---:|---:|
| LoRa | 95/200 | 112/200 | 实增益 118/200 | 21／27 | −5、−1 | −19 至 +7 |
| WiSig | 135/259 | 177/259 | R17 182/259 | 40／45 | +4、−9 | −22 至 +14 |

事后上限相对最终输出多保留了 LoRa 17 包、WiSig 42 包，两个数据集仍分别有 27、45 个固定参照正确但所有内部阶段均错误的包。该固定结构未达到阶段选择的推进条件。后续路径需要先改善内部阶段的恢复质量，再验证能否通过选择保留已有纠错。当前两套正式重训继续按既定权重和矩阵评分。 [LoRa 独立诊断](E:/type10-7/local_artifacts/20261130-phase1-shared-trajectory-pilot-s2026112979-r01/score/lora/report.md) · [WiSig 独立诊断](E:/type10-7/local_artifacts/20261130-phase1-shared-trajectory-pilot-s2026112979-r01/score/wisig/report.md)
