# Practical 偏移恢复的双向修正选择

**VERIFIED。** 两侧新增的同构选择网络完成源 U 拟合、留出定标及七景独立评分。反向修正带来了正向无法覆盖的部分纠错。源 U 留出上的两个选择器都未放行任何受测包，七景逐条复现原强分支，两种读出均未晋级。

## 结构、来源与代价

以冻结偏移平均版与完整强分支的波形差为修正方向，共同构造正向、反向和零剂量三项输出。每个输入保持原来的采样网格，LoRa 为 8,192 个复数采样点，WiSig 为 256 个双通道 IQ 点。沿八个等长区段比较接收、强分支、另一恢复分支和偏移修正之间的功率与复相关，送入同一个 2,908 参数小网络。网络为正向与反向各估计一次改对和改错概率。修正方向得分采用预计改对概率减 1.5 倍预计改错概率。两种读出共用训练权重。仅正向读出只搜索正向，双向读出一起搜索两种方向。

每侧用 2,048 个合法源 U 物理包拟合 240 步，留出 512 包。两次 Practical 观测与固定 Clean 子集按物理包同时分配。冻结识别器在源 U 上用同包 Clean 伪标签记录实际类别翻转，教师置信阈值为 0.80。定标在留出集合分别选择两个读出的阈值。两侧未读取源 U 真 TX，V 仅作独立评分，目标读取为 0。部署输入只有原生 IQ。

真实权重核验、远端进程驻留、七景全量冻结和独立评分均已核对。LoRa 与 WiSig 的反事实表准备耗时 83.10 和 13.35 秒，训练耗时 2.37 和 2.97 秒，七景预测耗时 119.37 和 28.92 秒。代码提交为 `6ec9b01032da7a36584e27800cde61c4c7682adf`。

[预登记](experiment.json) · [N607 真实权重和 GPU](project:/local_artifacts/20261202-phase1-unified-practical-signed-shift-source-s2026122411-r01/launch-first.json) · [执行与评分核验](artifact/readback/verified-summary.json)

## 源 U 留出反事实覆盖

下表对可信 Clean 伪标签计数。改对和改错相对零剂量强分支，每个视图都用同一物理包比较。

| 数据集 | 可信包景 | 正向改对／改错 | 反向改对／改错 | 只有反向能改对 | 其中低城区 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LoRa | 1096 | 23／39 | 20／34 | 20 | 12 |
| WiSig | 1112 | 5／5 | 10／10 | 10 | 8 |

按已知伪标签统计两个方向的改对并集为 LoRa 43 次和 WiSig 15 次。四个源域定标比较的阈值从 0.00 到 1.00，七档均选中零包。即使在阈值为零时，预测改对收益也没有超过拟合得到的预计改错代价。按预登记规则最终固定阈值 1.00。

[LoRa 留出阈值网格与训练读回](project:/local_artifacts/20261202-phase1-unified-practical-signed-shift-source-s2026122411-r01/readback/lora-fit.json) · [WiSig 留出阈值网格与训练读回](project:/local_artifacts/20261202-phase1-unified-practical-signed-shift-source-s2026122411-r01/readback/wisig-fit.json)

## 独立源 V 七景和分组

两侧全量预测冻结后再独立读取真值。LoRa 1,200 个物理包，WiSig 1,800 个物理包，均包括五台源接收机。各两个读出分别与 LoRa 原生实增益及 WiSig 完整 R17 在 8,400 和 12,600 条包景上逐条相同。最终 IQ 的实际相对 RMS 改动最大值为 0。Clean、六景均值、低城区及各分组准确率的净差均为 0。两侧完整强分支仍为本轮源域基线。

[逐场景判决及实际改动逐项核验](project:/local_artifacts/20261202-phase1-unified-practical-signed-shift-source-s2026122411-r01/readback/anchor-decision-equivalence.json) · [LoRa 逐台及逐发射机评分](artifact/readback/lora-source-scores.json) · [WiSig 逐台及逐发射机评分](artifact/readback/wisig-source-scores.json)

## 正式历史接收机

继续跟踪 LoRa N210-2、N210-3、Pluto-2、RTL-4、RTL-9 与 WiSig 14-7、8-8、7-14。前一轮源 V 偏移读出在 LoRa 低城区新覆盖了 23 个原三路均未判对的包，WiSig 新覆盖 3 个，同时在 WiSig 低城区出现索引 1 与索引 3 的反向混淆。本轮源域真实选择全部退回强分支，这些现象和正式历史面板各自保留原口径。正式目标测试等待同一共同候选在双侧晋级。

[偏移双分支七景与反向混淆](../20261202-phase1-unified-practical-shift-consensus-source-s2026122401-r01/report.md) · [八台历史正式重点机](../20261202-phase1-unified-practical-final-residual-source-s2026122391-r01/report.md)
