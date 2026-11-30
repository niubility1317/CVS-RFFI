# WiSig 恢复教师来源复核与受影响范围

## 发现和处理

本轮复核发现：R69 的四条候选均按源域固定末步训练，并在目标预测固定后完成历史评分；随后用户在完整结果公布后指定其中两阶段权重为 DURA v1 默认版本。`experiments/pamf_stage2_inference/frozen_version.json` 记录了指定发生在查看完整结果之后，但现有记录不足以确认目标指标是否参与该默认版本的指定。按 `docs/PROJECT_PROTOCOL.md` 的 checkpoint 继承规则，本任务把该默认权重作为训练教师的资格标为 **CHECKPOINT_PROVENANCE_UNVERIFIED**；其未验证状态不得作为满足 source-only 继承的证据。DURA v1 仍作为用户指定的冻结评测对照保留。

以下影响仅针对本对话的 WiSig 教师用途。保留原权重、预测和日志：

- `20261129-phase1-shared-distill-relaxed-wisig-s2026112979-r02` 已训练完成并进入同包预测，WiSig 来源资格未核实，不进入正式有效结果汇总或晋级；其 WiSig truth-side 等待评分器在尚未读取真值时停止。该组 LoRa 训练和测试独立，LoRa 本地评分等待器继续。
- `20261130-phase1-shared-extended-s2026112979-r01` 与 `20261130-phase1-shared-innovation-s2026112979-r01` 的 WiSig worker 分别为 PID 2522217 和 2565729，按预登记来源异常停止条件核对 PID／命令／工作目录后停止，独立读回确认退出；各自 LoRa worker 按原计划继续。合并训练状态在 LoRa 完成前可能仍显示 RUNNING；其 WiSig row 事件为 STOPPED，随后合并状态应记录失败。已排队的旧双侧 formal 会在缺失 WiSig 合法冻结权重时停止，不应重启或覆盖。

上一版 LoRa 全部预测与原先已固定的其他预登记预测完成后，使用本地 CPU truth-last 评分及 `experiments.pamf_lora_main.shared_distilled_lora_report` 生成 LoRa 单侧报告，包含同包对照、配对区间和 RX/TX 分组；明确标为单数据集证据，不作双数据集达标声明。WiSig 旧结果不用于该报告的验收判断。

## 合法源教师替代

原 R17 `20261020-phase1-restoration-unrolled-selfsup-s2026092701-m2-r17/unroll_unshared/native_map_prior/final.pt` 按目标访问前固定的源 V 规则选择 `unroll_unshared` 和固定末步 E20/4940，随后才执行目标确认；原报告明确 no-after-test-selection。R17 继承 R07，R07 为固定末步并继承从零训练、源 V 选定的 R02 `tf_unet_mixed`，三者的原 7/63/30 源角色和物理 ID 契约相同。本任务 WiSig 缓存来自原 R02 cache：`source_iq` 从 56700 个 U 中排除 4096 个源校准包，剩余 52604 个包仍属同一原 U 角色；不读取 U TX、源 V 或目标。[R17 实验](E:/type10-7/automation_reports/CV-SincNet/20261020-phase1-restoration-unrolled-selfsup-s2026092701-m2-r17/experiment.json)、[R07 实验](E:/type10-7/automation_reports/CV-SincNet/20261019-phase1-restoration-learned-action-source-s2026092701-r07/experiment.json)、[R02 实验](E:/type10-7/automation_reports/CV-SincNet/20261019-phase1-reception-restoration-selfsup-manysig-m6-r02/experiment.json)可追溯。

本次选 R17 的依据是上述源域来源资格，而非依据目标分数择优。在已曝光的 WiSig Main 同包历史测试中，R17 的六景均值、低城区和 clean 分别为 78.0616%、67.3821% 和 86.3905%，对应 DURA v1 为 79.3768%、68.8089% 和 86.6155%，差距分别为 −1.3152、−1.4268 和 −0.2250 个百分点；参见[历史同口径报告](E:/type10-7/local_artifacts/20261129-phase1-shared-scratch-relaxed-formal-score-s2026112967-r01/analysis/report.md)。这是两个冻结对照的描述性差异，未在此计算两者直接配对区间。新恢复器是否超过 DURA 必须由其已登记正式测试判断，历史目标统计不进入训练、阈值或权重选择。

可在相同用户授权内将 R17 作为冻结源波形教师，WiSig 新恢复器仍从随机初始化重新训练；识别教师、源 U 模拟配对、损失、seed 和各版原预算保持，分别使用新的不可覆盖 run。必须先在实际 checkpoint 上完成 no-query 首步检查，再冻结、预登记全七景、独立评分，并保留历史目标数据已曝光的范围说明。LoRa 已在对应结构从头训练，不因 WiSig 教师替代覆盖或停止；两侧结合时明确各自权重和来源。

替代 run 分别为 `20261130-phase1-shared-extended-wisig-r17-s2026112979-r02` 和 `20261130-phase1-shared-innovation-wisig-r17-s2026112979-r02`，两者模型 seed 2026112979、模拟 seed 2026112980、抽样 seed 2026112981，batch 16；依次固定 36000 和 10000 步末步，AdamW 3e-4、权重衰减 1e-4、余弦末值 3e-5。每个 run 仅有 WiSig 训练行，目标 GPU 分别 0 和 6、空闲显存至少 8192 MiB，其他 owner 健康任务不停止。源 U pseudo label 阈值、双教师 KL、波形及间隔损失沿用原版，新的波形教师为同合同源选择 R17，识别教师为授权的 Tri-SIG-TIME SSL F0 默认头。真实 checkpoint/source U 的 no-query 首步反向检查通过后立即训练；输出冲突、契约错误、非有限损失或梯度、非法目标访问及不能产生合法预测时停止受影响行并保留所有产物。

冻结后每条替代 WiSig 与对应独立重训的 LoRa 权重组成新登记的双侧预测版本；输入和 LoRa 15 RX×2000、WiSig cross_rx 126000／cross_both 42000 物理包及 clean＋六 practical 不变。所有预测固定后独立评分，按三个主要指标、逐景与同包差、置信区间及 RX/TX/day 分组报告；目标历史已曝光。新版本与受影响旧 WiSig 权重分别保留，任何旧教师产生的 WiSig 分数不作为有效验收依据。

每一结构各建独立正式预测、评分及时延 run：`20261130-phase1-shared-{extended|innovation}-r17-formal-s2026112979-r02`、`20261130-phase1-shared-{extended|innovation}-r17-formal-score-s2026112979-r02`、`20261130-phase1-shared-{extended|innovation}-r17-latency-s2026112979-r02`。预测在原 LoRa 行与替代 WiSig 行的固定末步权重均就绪后启动，真实源 U no-query smoke 后使用 GPU 3/7（各至少 8192 MiB 空闲）和原登记输入；LoRa 原组合 run 因停止其 WiSig 行而记为 FAILED 时，只有 LoRa 自身 `fit.json` 已冻结才能继续。沿用同包已固定直通、R17、实增益以及 DURA v1／LoRa 适配 R69 对照；DURA v1 只参与固定对照推理，不用作新训练教师。全部预测固定后独立 CPU truth-last，LoRa 本地、WiSig N607；按原始历史曝光标注。

时延 run 在两侧权重固定后，以源 U 先核对 batch 1／2 结果一致，再于 GPU 0 或 5 的一张卡测量 10 次预热和 100 次同步单包恢复加默认头，记录平均、中位、P95、设备和共享负载。训练、测试、评分和时延使用独立 run/output root；任一 provenance／契约错误、模型身份不符、权重 smoke 失败、输出冲突、非法真值访问或无法形成合法预测时只停止受影响 run，保留已有产物。可用数据预先 `VALIDATED_ONCE`，不另行重复校验或根据目标结果选权／重跑。

## 旧种子正式结果

种子 2026112979 的 Extended R17 和 Innovation R17 均已完成双数据集从头重训、双侧七景预测冻结及独立评分。LoRa 每景 30,000 包，WiSig 每景 168,000 包。此处沿用历史目标曝光范围。

| 数据集 | 版本 | 六景等权 | 低城区 | Clean |
|---|---|---:|---:|---:|
| LoRa | 实增益对照 | 82.2967% | 62.1167% | 95.5467% |
| LoRa | Innovation R17 | 74.4567% | 49.0033% | 94.6767% |
| LoRa | Extended R17 | 70.6944% | 49.0767% | 94.6733% |
| WiSig | DURA v1 对照 | 79.3768% | 68.8089% | 86.6155% |
| WiSig | Innovation R17 | 70.3912% | 49.4780% | 86.1411% |
| WiSig | Extended R17 | 57.9674% | 43.0125% | 84.4042% |

Extended R17 相对三项匹配强对照均未达到。六景等权的 LoRa 同包改对 8,531 次、改错 29,415 次，净少 20,884 次包-场景识别，差 −11.6022 个百分点，95% 配对区间为 −11.8562 至 −11.3411。WiSig 改对 46,804 次、改错 262,611 次，净少 215,807 次，差 −21.4094 个百分点，95% 配对区间为 −21.5721 至 −21.2588。两侧低城区分别净少 3,912 和 43,338 包。

逐场景对匹配强对照的最大分组退化，LoRa 为 `b200_2` 接收机在高郊区 −20.35 个百分点和 TX34 在高郊区 −55.40 个百分点。WiSig 为 `8-8` 接收机在低城区 −35.43 个百分点、TX `14-7` 在高郊区 −51.14 个百分点，以及日期 `2021-03-08` 在低城区 −28.33 个百分点。LoRa 数据缺逐包日期。版本之间同时改变了实增益作用位置、步数和 LoRa batch，本结果比较两套方案的整体表现。

Extended R17 每侧 4,666,163 个恢复参数，训练耗时 LoRa 33,076.29 秒、WiSig 31,268.19 秒，峰值 CUDA 分配分别 4,244,732,416 字节和 645,571,072 字节。单包恢复加默认头实测均值分别 128.880 ms 和 119.163 ms。逐景、对照、配对区间和分组见完整报告。 [Extended R17](E:/type10-7/local_artifacts/20261130-phase1-shared-extended-r17-formal-score-s2026112979-r02/analysis/report.md) · [Innovation R17](E:/type10-7/local_artifacts/20261130-phase1-shared-innovation-r17-formal-score-s2026112979-r02/analysis/report.md)

## 低城区改对、改错与开发包敏感性

按 LoRa 实增益与 WiSig DURA v1 的同包正误统计。改对率以对照原错包为分母，改错率以对照原对包为分母。在保持实测改对数的条件下，持平要求改错数至多等于改对数，表中换算为相应的对照原对包改错率上限。

| 数据集 | 版本 | 原错包改对率 | 原对包改错率 | 持平所需改错率上限 | 净退化接收机 |
|---|---|---:|---:|---:|---:|
| LoRa | Innovation R17 | 20.21% | 33.44% | 12.33% | 15/15 |
| LoRa | Extended R17 | 20.96% | 33.77% | 12.78% | 15/15 |
| WiSig | Innovation R17 | 30.06% | 41.72% | 13.63% | 7/7 |
| WiSig | Extended R17 | 25.85% | 49.21% | 11.72% | 7/7 |

Extended R17 的 LoRa 低城区相对直通净增 408 包，但相对原生实增益仍净少 3,912 包。两个数据集的低城区差距覆盖全部接收机。WiSig 的 Extended 相对 Innovation 少改对 2,206 包、多改错 8,656 包，说明两类转移都需要改善。后续候选按原登记目标小筛查同时报告这些转移和净值。

排除本任务已使用的 LoRa 1,200 包和 WiSig 13,968 包后，样本数分别为 28,800 和 154,032。两个版本、两个数据集的六景、低城区和 clean 相对强对照仍全部为负，排除前后的 95% 配对区间上界均低于零。绝对差距的最大变化为 0.6065 个百分点，出现在 Extended WiSig 六景。两版相对顺序仅在 LoRa clean 从相差 1 包变为持平。该子集检查反映指定开发包的影响，仍有历史目标曝光。 [Extended 配对明细](E:/type10-7/local_artifacts/20261130-phase1-shared-extended-r17-formal-score-s2026112979-r02/analysis/paired.csv) · [Innovation 配对明细](E:/type10-7/local_artifacts/20261130-phase1-shared-innovation-r17-formal-score-s2026112979-r02/analysis/paired.csv)
