# LoRa／WiSig 共用 DURA 与实增益研发记录

## 目标与边界

目标是一个两数据集共用核心、允许各自输入适配和合法独立权重的恢复方法。正式验收分别比较同包输入直通、当前 DURA、合法匹配实增益和新方法；clean、六种 practical、逐 RX/TX/day、配对改对改错及不确定性均按用户目标报告。两数据集分别完成全部正式预测及独立评分，且六景等权均值、低城区、clean 均达到各自可用对照的较高值后，目标才能完成。

本轮固定源 V 小筛查：LoRa `b200_1` 的 60 条物理包、WiSig RX1 的 360 条；每条均评估 clean 和 `practical_low_urban`。固定同包信道观测、冻结原识别器及默认头；先固定完整预测，再独立连接源 V 真值。LoRa 对所有可用对照的两个固定半区各净增至少 1 包、clean 净损失不超过 1 包；WiSig 各半区净增至少 2 包、clean 净损失不超过 2 包。源 V 已被以下多轮研发反复曝光，属于开发筛查数据。历史 LoRa Full 测试也已有曝光背景；目标 IQ、目标真值和目标统计未用于本轮训练或筛查。

LoRa 实增益原版的历史 Full：六景均值 82.2967%、低城区 62.1167%、clean 95.5467%。其权重及 E104 指导、伪标签训练祖先保留。原固定 DURA v1 是 WiSig 契约 R69；LoRa 筛查中 `R69 适配`是 LoRa 合法源训练的同架构独立权重，不能当作原 WiSig checkpoint。WiSig 实增益为该数据集独立合法源训练，未加载 LoRa 权重。当前尚缺对应目标正式测试中的新候选及必要匹配对照。

### 实际目标测试进展

2026-11-29 对进展、已曝光面板互补性、研发流程反省及后续路径的完整分析见[研发诊断](SHARED_DURA_REALGAIN_DIAGNOSIS_20261129.md)。逐频编码选择候选的[目标筛查](../../automation_reports/CV-SincNet/20261129-phase1-shared-spectrumrank-target-pilot-s2026112957-r01/report.md)两侧未通过：LoRa 低城区相对实增益正确包集合相同，WiSig 相对 R17 净 0、半区 +1/-1，WiSig clean 相对 DURA 净 -6，区间 -12 至 -1 包。

按研发诊断转向共同困难包直接恢复：[小规模目标筛查](../../automation_reports/CV-SincNet/20261129-phase1-shared-jointfailure-target-pilot-s2026112957-r01/report.md)两侧未达到原门槛：LoRa 低城区 117/200、实增益 118/200，WiSig 候选与 R17 均为 182/259；clean 均通过保持检查。按用户最新要求，两数据集七景全接收机正式测试已在本轮小筛查评分前预登记并启动。r01 的 LoRa 信道子进程导入失败，r02 的 LoRa smoke 导入顺序失败；[r03 技术补跑](../../automation_reports/CV-SincNet/20261129-phase1-shared-jointfailure-formal-s2026112957-r03/report.md)已通过真实权重及线程／串行信道检查，复用 r01 已完成的 LoRa clean，原 WiSig worker 健康继续。全部预测固定后独立评分；正式结论待完成。

[正式独立评分接力](../../automation_reports/CV-SincNet/20261129-phase1-shared-jointfailure-formal-score-s2026112957-r01/report.md)已启动：WiSig 在 N607 CPU、LoRa 在本机 CPU 等待两数据集全部预测冻结后分别评分；冻结前不连接真值。WiSig 已曝光开发预测共 13968 个物理 ID，LoRa b200_2 为 0..1199，正式报告同时列全量与排除本任务开发样本的结果，并披露历史 Full/Main 真值曝光。

用户要求以目标测试确认性能；已冻结的物理求解共同方法在开发目标测试上未达到两数据集筛查门槛。LoRa b200_2 低城区 123/200，对实增益 127/200 改对 1、改错 5；WiSig RX0/1-1 低城区 191/286，对固定 DURA v1 198/286 改对 16、改错 23。clean 分别 200/200 和 243/286，WiSig 与 DURA 同数但有 3 对 3 错的互换。[目标测试报告](../../automation_reports/CV-SincNet/20261128-phase1-shared-physicalsolve-target-pilot-s2026112957-r03/report.md)包含区间、逐 TX/日期、对照来源和测试曝光。源 V 只作参考；两景单 RX 开发测试不代表正式七景或全接收机验收。

相位跟踪共同方法也在同一已曝光目标样本独立评分：LoRa 低城区 124/200，对实增益 127/200 改对 2、改错 5；WiSig 192/286，对 DURA v1 198/286 改对 17、改错 23。两侧 clean 总数保持，两侧均未通过筛查。[相位跟踪目标测试报告](../../automation_reports/CV-SincNet/20261128-phase1-shared-phasetrack-target-pilot-s2026112957-r01/report.md)记录同包区间和曝光。

完整相位、实增益与物理求解融合法在不重叠的新开发目标样本上独立评分：LoRa b200_2 低城区 117/200，实增益 118/200，同包改对 2、改错 3；WiSig RX0/1-1 为 179/259，DURA v1 172/259、R17 182/259，相对 R17 改对 6、改错 9。WiSig 相对 DURA 净 +7 的 95% 配对区间为 -6 至 +19 包；两数据集均未达到对全部可用对照的预登记筛查规则。[完整融合目标测试](../../automation_reports/CV-SincNet/20261128-phase1-shared-fullfusion-target-pilot-s2026112957-r01/report.md)包含逐组差异及曝光，候选登记时前期目标结果已可见。

共享相位和实增益先验直接送入两步物理 MAP 的版本，固定第 1000 步后在独立于前述 pilot 的目标样本评分：LoRa 低城区 103/200、实增益 134/200，改对 5、改错 36，配对 95% 区间 -43 至 -19 包；WiSig 179/259、R17 178/259，同包改对 9、改错 8，固定半区净 0/+1。两侧均未达到预登记门槛，保留[目标报告](../../automation_reports/CV-SincNet/20261128-phase1-shared-directmap-target-pilot-s2026112957-r01/report.md)。先前目标结果在设计时已曝光，源 V 只作参考。

共同逐包松弛 MAP 在固定 1000 步后完成不重叠的[目标开发测试](../../automation_reports/CV-SincNet/20261128-phase1-shared-relaxedmap-target-pilot-s2026112957-r01/report.md)：LoRa 低城区 113/200，对实增益 112/200 改对 5、改错 4，半区 0/+1、95% 配对区间 -5 至 +7 包；WiSig 177/259，对 R17 173/259 改对 8、改错 4，半区 +1/+3、区间 -3 至 +11，对 DURA 173/259 净 +4。clean 两侧检查通过，但两侧相对全部对照的固定分半净收益均未达筛查门槛。早期测试曝光背景继续披露。

共同逐频实数松弛增益在固定 1000 步后完成不重叠[目标开发测试](../../automation_reports/CV-SincNet/20261128-phase1-shared-spectralmap-target-pilot-s2026112957-r01/report.md)：LoRa 低城区 118/200，实增益 123/200，同包改对 5、改错 10，半区 -4/-1、95% 配对区间 -13 至 +2 包。WiSig 191/259，对 R17 186/259 改对 9、改错 4，半区 +1/+4；对 DURA 176/259 改对 27、改错 12，净 +15，区间 +3.975 至 +27。clean 两侧通过，但两侧相对全部可用对照的固定分半净收益均未达预登记门槛。早期测试曝光背景继续披露。

原生幅度锚点共同候选固定 1000 步后完成[目标开发测试](../../automation_reports/CV-SincNet/20261128-phase1-shared-nativeanchor-target-pilot-s2026112957-r01/report.md)：LoRa 低城区与实增益均 109/200，改对 6、改错 6，固定半区 +3/-3、95% 配对区间 -7 至 +7 包；WiSig 186/259，对 R17 180/259 改对 9、改错 3，半区 +5/+1、区间 0 至 +13，对 DURA 176/259 净 +10。两侧均未达固定分半筛查门槛，clean 检查通过。当前保留 LoRa 0..1199 及 WiSig 七个预测池的曝光记录；后续优先复用已曝光筛查包开展研发，保留未使用物理包用于必要的独立扩展和验收。

统一归一频率尺度候选固定 1000 步后完成[已曝光同包目标筛查](../../automation_reports/CV-SincNet/20261128-phase1-shared-scaledfrequency-target-pilot-s2026112957-r01/report.md)：LoRa 低城区 116/200，对实增益 118/200 改对 6、改错 8，半区 0/-2、95% 配对区间 -9 至 +5 包；WiSig 180/259，对 R17 182/259 改对 6、改错 8，半区 +4/-6、区间 -9 至 +5，对 DURA 172/259 净 +8。两侧均未通过固定筛查门槛。该筛查复用完整融合法的 LoRa 200..399 与 WiSig 2000 位置，保护未使用的预留样本。

源 U 高置信伪标签 CE（阈值 0.95、权重 0.2）共同候选在固定 1000 步后完成[已曝光同包目标筛查](../../automation_reports/CV-SincNet/20261128-phase1-shared-pseudolabel-target-pilot-s2026112957-r01/report.md)：LoRa 低城区 117/200，对实增益 118/200 改对 7、改错 8，半区 +1/-2、95% 配对区间 -8 至 +6 包；WiSig 180/259，对 R17 182/259 改对 6、改错 8，半区 +4/-6、区间 -9 至 +5。两侧均未通过固定筛查门槛。包括一次 smoke 的源伪标签接受量分别为 1853/2002、15450/16016。

三先验候选固定 1000 步后完成[已曝光同包目标筛查](../../automation_reports/CV-SincNet/20261129-phase1-shared-allpriors-target-pilot-s2026112957-r01/report.md)：LoRa 低城区 115/200，对实增益 118/200 改对 4、改错 7，半区 +1/-4、95% 配对区间 -9 至 +3 包；WiSig 179/259，对 R17 182/259 改对 9、改错 12，半区 +1/-4、区间 -12 至 +6。两侧 clean 检查通过，困难场景均未通过固定筛查门槛。各自三个先验可训练参数 2507526，LoRa/WiSig 实际训练耗时约 1249.73/722.53 秒。

困难源伪标签候选在三先验共同方法上，对源 U clean 教师高置信伪标签下当前恢复输出错误的样本加权 5 倍。固定 1000 步后完成[已曝光同包目标筛查](../../automation_reports/CV-SincNet/20261129-phase1-shared-hardpseudo-target-pilot-s2026112957-r01/report.md)：LoRa 低城区 115/200，相对实增益 118/200 改对 5、改错 8，半区 0/-3，95% 配对区间 -10 至 +4 包；WiSig 179/259，相对 R17 182/259 改对 9、改错 12，半区 -1/-2，区间 -12 至 +6 包。两侧 clean 保持，困难场景均未通过。目标数据和统计不参与训练或选权重。

信道估计联合训练候选将各数据集的 R17 信道作用估计器与三个展开先验、共同实增益 MAP 联合训练，粗恢复冻结。相同训练授权与 1000 步预算后完成[已曝光目标同包筛查](../../automation_reports/CV-SincNet/20261129-phase1-shared-action-target-pilot-s2026112957-r02/report.md)：LoRa 低城区 115/200，相对实增益 118/200 改对 5、改错 8，半区 0/-3，区间 -10 至 +4；WiSig 179/259，相对 R17 182/259 改对 12、改错 15，半区 +2/-5，区间约 -13 至 +7。WiSig clean 222/259，相对 DURA 227/259 改错 5，净 -5，区间 -10 至 -1，超过保持上限；两侧均未通过。r01 控制器因 GPU 容量不足在训练前退出，r02 技术补跑完成。

clean 教师一致性候选在同一结构和源域权限下加入权重 1.0 的 clean 教师 KL，完成[已曝光目标筛查](../../automation_reports/CV-SincNet/20261129-phase1-shared-cleanteacher-target-pilot-s2026112957-r01/report.md)：LoRa 低城区 117/200，相对实增益 118/200 改对 4、改错 5，半区 0/-1，区间 -7 至 +5；WiSig 176/259，相对 R17 182/259 改对 11、改错 17，半区 +1/-7，区间 -16 至 +4。WiSig clean 225/259，相对 DURA 227/259 净 -2，达到筛查保持下限；两侧困难场景未通过。

2000 步变体从各数据集合规父模型独立训练，保持 clean 教师与共同 DURA/实增益目标，增加源 U 曝光；完成[已曝光目标同包筛查](../../automation_reports/CV-SincNet/20261129-phase1-shared-cleanlong-target-pilot-s2026112957-r01/report.md)。LoRa 低城区 114/200，相对实增益 118/200 改对 6、改错 10，半区 -1/-3，区间 -12 至 +3；WiSig 176/259，相对 R17 182/259 改对 13、改错 19，半区 0/-6，区间 -17 至 +5。两侧 clean 保持，困难场景均未通过。

原生实增益联合训练候选以共同 DURA 物理求解和损失为核心，分别更新 LoRa 原生频谱创新和 WiSig 独立实增益分支，并保留独立冻结的原对照。完成[已曝光目标同包筛查](../../automation_reports/CV-SincNet/20261129-phase1-shared-jointreal-target-pilot-s2026112957-r01/report.md)：LoRa 低城区 117/200，相对实增益 118/200 改对 4、改错 5，半区 0/-1，区间 -7 至 +5；WiSig 179/259，相对 R17 182/259 改对 13、改错 16，半区 +1/-4，区间 -13 至 +8。两侧 clean 保持，困难场景均未通过。

源配对信道一致性候选在共同实增益与 DURA 联合训练中加入源 U 配对观测一致性，固定权重 0.1，不读取信道标签或 U TX。完成[已曝光目标同包筛查](../../automation_reports/CV-SincNet/20261129-phase1-shared-actionpair-target-pilot-s2026112957-r01/report.md)：LoRa 低城区 115/200，相对实增益 118/200 改对 3、改错 6，半区 -1/-2，区间 -9 至 +3；WiSig 178/259，相对 R17 182/259 改对 12、改错 16，半区 +2/-6，区间约 -14 至 +6。两侧 clean 保持，困难场景均未通过。

双源模拟视图候选对同一合法源 U 包生成 practical 与独立通用物理受扰视图，保留 clean 教师、信道观测约束和共同求解，等权训练；完成[已曝光目标同包筛查](../../automation_reports/CV-SincNet/20261129-phase1-shared-twinview-target-pilot-s2026112957-r01/report.md)。LoRa 低城区 119/200，相对实增益 118/200 改对 4、改错 3，半区 +3/-2，区间 -4 至 +6；WiSig 173/259，相对 R17 182/259 改对 8、改错 17，半区 0/-9，区间 -19 至 0。两侧 clean 保持，困难场景均未通过。

源教师锚点间隔候选对置信度至少 0.95 的源 U clean 教师伪类，约束恢复后的分类间隔相对冻结原专家增加 0.1；完成[已曝光目标同包筛查](../../automation_reports/CV-SincNet/20261129-phase1-shared-anchormargin-target-pilot-s2026112957-r01/report.md)。LoRa 低城区 117/200，相对实增益 118/200 改对 3、改错 4，半区 0/-1，区间 -6 至 +4；WiSig 180/259，相对 R17 182/259 改对 7、改错 9，半区 -1/-1，区间 -10 至 +6。两侧 clean 保持，困难场景均未通过。

逐包置信度回退候选独立按相同合法源域配方训练，推理时用冻结默认头比较恢复与原专家的单包置信度，选择实际 IQ 后再次识别，额外两次 F 前向；完成[已曝光目标筛查](../../automation_reports/CV-SincNet/20261129-phase1-shared-confguard-target-pilot-s2026112957-r01/report.md)。LoRa 低城区 115/200，相对实增益 118/200 改对 1、改错 4，半区 -2/-1，区间 -8 至 +1；WiSig 185/259，相对 R17 182/259 改对 6、改错 3，半区 +3/0，区间 -3 至 +9；相对 DURA 172/259 净 +13，区间 +1 至 +25。两侧 clean 保持，困难场景均未通过所有对照的半区门槛。

四路逐包置信度候选从 R17、原实增益、输入和共同恢复四种当前包 IQ 中选最高冻结默认头置信度，再对所选 IQ 识别；推理额外四次 F 前向及多路恢复成本。各侧独立源训练，[已曝光目标同包筛查](../../automation_reports/CV-SincNet/20261129-phase1-shared-multiguard-target-pilot-s2026112957-r01/report.md)两侧均未通过：LoRa 低城区 92/200，相对实增益 118/200 改对 16、改错 42，半区 -12/-14，配对区间 -40 至 -12 包；WiSig 184/259，相对 R17 182/259 改对 8、改错 6，半区 +6/-4，区间 -5 至约 +9 包，clean 相对 DURA 净 -4 超出容忍。原 DURA v1 的 LoRa 同契约权重仍不可用，LoRa R69 为独立源训练适配。

源教师校准候选在合法源 U 模拟配对上，用 clean 冻结教师伪标签学习输入、R17、实增益与相位对齐融合四路的识别可靠度，推理对当前包四路选择实际 IQ 再经同一冻结默认头识别。两侧共用结构、分别训练权重；[已曝光目标筛查](../../automation_reports/CV-SincNet/20261129-phase1-shared-calibrated-target-pilot-s2026112957-r01/report.md)两侧均未晋级：LoRa 低城区 118/200，相对实增益改对 6、改错 6，半区 0/0，区间约 -7 至 +6 包；WiSig 182/259，相对 R17 改对 2、改错 2，半区 +1/-1，区间 -4 至 +4 包。LoRa clean 保持，WiSig clean 相对 DURA 净 -2 达容忍下限。

成对排序候选使用相同四路和源教师伪标签，重点训练正确与错误分支之间的排序，并保留 0.1 倍可靠度校准；[已曝光目标筛查](../../automation_reports/CV-SincNet/20261129-phase1-shared-pairrank-target-pilot-s2026112957-r01/report.md)两侧均未晋级：LoRa 低城区 117/200，相对实增益 118/200 改对 0、改错 1，半区 0/-1，区间 -3 至 0 包；WiSig 182/259，相对 R17 改对 2、改错 2，半区 +1/-1，区间 -4 至 +4 包。LoRa clean 保持，WiSig clean 相对 DURA 净 -1。

物理特征排序候选在源教师成对排序上增加分支相对当前接收包的功率、失真、相关性和归一化频谱差；两侧共同结构、独立训练权重。[已曝光目标筛查](../../automation_reports/CV-SincNet/20261129-phase1-shared-physicalrank-target-pilot-s2026112957-r01/report.md)两侧均未晋级：LoRa 低城区 117/200，相对实增益 118/200 改对 5、改错 6，半区 0/-1，区间 -7 至 +5 包；WiSig 182/259，相对 R17 改对 1、改错 1，半区 +1/-1，区间 -3 至 +3 包。LoRa clean 保持，WiSig clean 相对 DURA 净 -2 达容忍下限。

## 固定低城区源 V 筛查结果

下表单位为正确包数；LoRa 分母 60，WiSig 分母 360。LoRa 原输入/R17/实增益/R69 适配依次为 30/15/34/33；WiSig 原输入/R17/实增益/DURA v1 为 200/332/190/313。R17 是用户指定优先研究路线之一，R69 只作为已固定或合法适配的对照。

| 共用版本 | LoRa | WiSig | 状态与证据 |
| --- | ---: | ---: | --- |
| R17 + 实增益物理残差 | 15 | 233 | 未晋级，[报告](../../automation_reports/CV-SincNet/20261128-phase1-shared-r17-realgain-s2026112893-r01/report.md) |
| 双先验逐频实增益 | 18 | 157 | 未晋级，[报告](../../automation_reports/CV-SincNet/20261128-phase1-shared-twoprior-realgain-s2026112901-r01/report.md) |
| 逐频凸组合 | 18 | 145 | 未晋级，[报告](../../automation_reports/CV-SincNet/20261128-phase1-shared-convex-realgain-s2026112905-r01/report.md) |
| 源波形误差整包门控 | 15 | 190 | 未晋级，[报告](../../automation_reports/CV-SincNet/20261128-phase1-shared-selector-realgain-s2026112909-r01/report.md) |
| 双扰动一致性整包门控 | 17 | 190 | 未晋级，[报告](../../automation_reports/CV-SincNet/20261128-phase1-shared-consistency-selector-s2026112913-r01/report.md) |
| 信号统计矩门控 | 15 | 190 | 未晋级，[报告](../../automation_reports/CV-SincNet/20261128-phase1-shared-moment-selector-s2026112917-r01/report.md) |
| 源对比表征门控 | 15 | 190 | 未晋级，[报告](../../automation_reports/CV-SincNet/20261128-phase1-shared-contrastive-selector-s2026112921-r01/report.md) |
| 冻结识别器置信度路由 | 26 | 333 | 未晋级；识别器参与逐包推理，[报告](../../automation_reports/CV-SincNet/20261128-phase1-shared-confidence-route-s2026112925-r01/report.md) |
| 原输入识别一致性路由 | 28 | 297 | 未晋级；识别器参与逐包推理，[报告](../../automation_reports/CV-SincNet/20261128-phase1-shared-agreement-route-s2026112929-r01/report.md) |
| DURA 前向残差路由 | 18 | 332 | 未晋级，[报告](../../automation_reports/CV-SincNet/20261128-phase1-shared-physics-route-s2026112933-r01/report.md) |
| 源教师指导整包门控 | 33 | 190 | 未晋级；同预算 F-free 对照为 15/190，[报告](../../automation_reports/CV-SincNet/20261128-phase1-shared-teacher-selector-s2026112937-r01/report.md) |
| 源教师指导包级连续融合 | 25 | 220 | 未晋级；同预算 F-free 对照为 15/199，[报告](../../automation_reports/CV-SincNet/20261128-phase1-shared-teacher-mixture-s2026112941-r01/report.md) |
| 源教师指导逐频实增益，从实增益起步 | 30 | 193 | 未晋级；同预算 F-free 对照为 16/144，[报告](../../automation_reports/CV-SincNet/20261128-phase1-shared-teacher-direct-s2026112945-r01/report.md) |
| 源教师指导逐频实增益，从 R17 起步 | 31 | 178 | 未晋级；同 seed F-free 对照为 15/162，[报告](../../automation_reports/CV-SincNet/20261128-phase1-shared-r17-teacher-direct-s2026112949-r01/report.md) |
| 源教师指导 1% 有界逐频实增益 | 33 | 333 | 未晋级；同 seed F-free 对照为 34/332，[报告](../../automation_reports/CV-SincNet/20261128-phase1-shared-bounded-teacher-s2026112957-r01/report.md)。共用网络与上限，独立权重的起点由已曝光源 V 决定：LoRa 实增益、WiSig R17 |
| 源教师指导 2% 有界逐频实增益 | 34 | 333 | 未晋级；同 seed F-free 对照为 34/332，[报告](../../automation_reports/CV-SincNet/20261128-phase1-shared-bounded2-teacher-s2026112957-r01/report.md)。LoRa 相对实增益净 0 包，WiSig 相对 R17 净 +1 包，固定半区均未达门槛；2% 根据已曝光的 1% 源筛查结果提出 |
| 源教师及锚点分布保持 | 34 | 333 | 未晋级，[报告](../../automation_reports/CV-SincNet/20261128-phase1-shared-anchor-consistency-s2026112957-r01/report.md)。相对 LoRa 实增益净 0、WiSig R17 净 +1，两个固定半区均未达门槛；同 seed 2% 教师版对照分别净 0、0 |
| 5% 修正的源教师及锚点分布保持 | 33 | 331 | 未晋级，[报告](../../automation_reports/CV-SincNet/20261128-phase1-shared-anchor5-consistency-s2026112957-r01/report.md)。相对 LoRa 实增益及 WiSig R17 均净 -1 包；2% 锚点保持版尚未出结果前登记 |
| 源伪标签保守专家路由 | 34 | 332 | 未晋级，[报告](../../automation_reports/CV-SincNet/20261128-phase1-shared-risk-router-s2026112957-r01/report.md)。LoRa 和 WiSig 相对各自强锚点均改对 0、改错 0；推理仅使用当前包与两个专家 |
| 源伪标签纠错加权专家路由 | 34 | 190 | 未晋级，[报告](../../automation_reports/CV-SincNet/20261128-phase1-shared-risk8-router-s2026112957-r01/report.md)。LoRa 相对实增益净 0；WiSig 相对 R17 改对 9、改错 151，净 -142；正例权重 8，负例 1 |
| 冻结识别器置信度辅助路由 | 34 | 332 | 两侧均未晋级；相对各自强锚点改对 0、改错 0。LoRa 首次加载失败后通过[技术补跑](../../automation_reports/CV-SincNet/20261128-phase1-shared-confidence-lora-retry-s2026112957-r01/report.md)完成筛查。训练及推理使用同数据集冻结 F，推理每包额外两次 F 前向 |
| 大容量共享逐频实增益 | 31 | 331 | 两侧未晋级，[报告](../../automation_reports/CV-SincNet/20261128-phase1-shared-wide-gain-s2026112957-r01/report.md)。LoRa 相对实增益改对 0 改错 3；WiSig 相对 R17 改对 1 改错 2。网络 467,842 参数，clean 保持 |
| 源 U practical 模拟配对训练 | 34 | 334 | 两侧未晋级，[报告](../../automation_reports/CV-SincNet/20261128-phase1-shared-practical-pairs-s2026112957-r01/report.md)。LoRa 相对实增益改对 0、改错 0；WiSig 相对 R17 改对 5、改错 3、半区 +3/-1，区间 -4 至 +8 |
| 4096 包源 U practical 模拟配对训练 | 34 | 333 | 两侧未晋级，[报告](../../automation_reports/CV-SincNet/20261128-phase1-shared-practical4k-s2026112957-r01/report.md)。LoRa 相对实增益净 0；WiSig 相对 R17 改对 2、改错 1、半区 +1/0，区间 -2 至 +4 |
| 低城区加权源 U practical 模拟训练 | 35 | 332 | 两侧未晋级，[报告](../../automation_reports/CV-SincNet/20261128-phase1-shared-practical-urban-s2026112957-r01/report.md)。LoRa 相对实增益改对 1、改错 0、半区 +1/0，区间 0 至 +3；WiSig 相对 R17 改对 2、改错 2、半区 -1/+1，区间 -4 至 +4 |
| 20% 修正的低城区加权源 U 模拟 | 35 | 332 | 两侧未晋级，[报告](../../automation_reports/CV-SincNet/20261128-phase1-shared-practical-urban20-s2026112957-r01/report.md)。相对同 seed 5% 加权版，两个数据集 clean 与低城区改对 0、改错 0；正误一致不代表 IQ 完全相同 |
| 共享专家互谱相位实增益 | 35 | 332 | 两侧未晋级，[报告](../../automation_reports/CV-SincNet/20261128-phase1-shared-phase-gain-s2026112957-r01/report.md)。相对无互谱同源训练版，两个数据集 clean 和低城区的正确包集合一致，改对 0、改错 0 |
| practical 源域无新增教师匹配对照 | 32 | 330 | 两侧未晋级，[报告](../../automation_reports/CV-SincNet/20261128-phase1-shared-practical-mse-s2026112957-r01/report.md)。同包教师版相对本对照 LoRa 改对 4 改错 1、净 +3（区间 -1 至 +7），WiSig 改对 5 改错 3、净 +2（区间 -3 至 +8）；LoRa 实增益父专家保留历史教师祖先 |
| 共享逐包专家对齐实增益 | 34 | 332 | 两侧未晋级，[报告](../../automation_reports/CV-SincNet/20261128-phase1-shared-aligned-gain-s2026112957-r01/report.md)。LoRa 相对实增益改对 1、改错 1；WiSig 相对 R17 改对 2、改错 2，clean 均保持 |
| 源教师一致性门控锚点损失 | 35 | 332 | 两侧未晋级，[报告](../../automation_reports/CV-SincNet/20261128-phase1-shared-agreement-loss-s2026112957-r01/report.md)。LoRa 相对实增益改对 1、改错 0；WiSig 相对 R17 改对 3、改错 3，clean 均保持 |
| 共同实增益与 R17 末步先验联合训练 | 34 | 321 | 两侧未晋级，[报告](../../automation_reports/CV-SincNet/20261128-phase1-shared-trainprior-gain-s2026112957-r01/report.md)。LoRa 相对实增益改对 0、改错 0；WiSig 相对 R17 改对 1、改错 12，clean 均保持 |
| 1% 有界 R17 末步先验与共同实增益 | 34 | 330 | 两侧未晋级，[报告](../../automation_reports/CV-SincNet/20261128-phase1-shared-boundedprior-gain-s2026112957-r01/report.md)。LoRa 相对实增益正确包相同；WiSig 相对 R17 改对 4、改错 6，clean 均保持 |
| 源教师分类间隔保持与有界先验 | 34 | 330 | 两侧未晋级，[报告](../../automation_reports/CV-SincNet/20261128-phase1-shared-marginprior-gain-s2026112957-r01/report.md)。LoRa 相对实增益正确包相同；WiSig 相对 R17 改对 3、改错 5，clean 均保持 |
| 整包频谱实增益与有界先验 | 33 | 332 | 两侧未晋级，[报告](../../automation_reports/CV-SincNet/20261128-phase1-shared-fullspectrum-gain-s2026112957-r01/report.md)。LoRa 相对实增益改错 1；WiSig 相对 R17 改对 4、改错 4，clean 均保持 |
| 整包增益与 DURA 两步物理求解差分 | 32 | 333 | 源域两侧原门槛未通过，[报告](../../automation_reports/CV-SincNet/20261128-phase1-shared-physicalsolve-gain-s2026112957-r01/report.md)。用户要求以实际目标测试确认性能，已另启动两数据集目标小规模测试 |

真实预测、逐对照 clean、改对改错、分半结果和配对区间见各报告及其 `screen-score.json`，不得从表中推断正式测试分数。示例：教师包级连续融合在 WiSig 类别 3 为 10/55，R17 为 46/55，存在明确单类退化。源 U 教师训练得到用户单独授权，方法属于 F-guided，祖先、伪标签和额外成本见各报告。无教师训练控制只表示新增模块不读取教师，LoRa 实增益父专家仍保留既有 E104 指导祖先。

## 仍需完成

R17 原始和逐包归一化路径的独立诊断在上述两个数据集、两景固定源 V 样本上预测逐包一致；这不证明波形逐值一致或其他条件一致。用户最新要求实际目标测试确认性能，源 V 仅作参考。已冻结候选先进行预登记小规模目标测试并记录曝光，模型和阈值不使用目标信号或标签拟合；保留其余物理样本用于后续正式验收。补齐未有匹配预测的对照、全景预测、独立 truth-last、逐 RX/TX/day、paired CI、总参数、训练／显存及实测端到端时延。LoRa 和 WiSig 分别判断，缺项如实保留。
