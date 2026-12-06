# 源包类别分差与原生 Clean 保护的观测残差版

两边各完成 3,200 步重训。全部预登记预测固定后，由 CPU 独立接入真值。WiSig 真实 IQ 的 Clean 保护通过同包比较，低城区准确率和 DURA 持平，低郊区仍有明显退化。LoRa 保持 Clean，低城区略低于实增益。两侧均未晋级全量。

| 固定接收机／强对照与场景 | 候选／对照准确率 | 改对／改错 | 净变化 | 95% 配对区间（百分点） |
| --- | ---: | ---: | ---: | ---: |
| LoRa N210-3／实增益 Clean | 100.0000%／100.0000% | 0／0 | +0 | [+0.0000, +0.0000] |
| LoRa N210-3／实增益 低城区 | 62.7500%／63.3750% | 1／6 | -5 | [-1.3750, +0.0000] |
| WiSig 14-7／DURA Clean | 80.9167%／79.5833% | 20／4 | +16 | [+0.5833, +2.1667] |
| WiSig 14-7／DURA 低城区 | 66.8333%／66.8333% | 133／133 | +0 | [-2.6688, +2.7500] |
| WiSig 14-7／DURA 低郊区 | 78.1667%／82.7500% | 41／96 | -55 | [-6.4167, -2.7479] |

## Clean 保护和困难场景分解

WiSig 同权重启用 Clean 保护后改对 28 包、改错 5 包，净增 23 包，95% 配对分差为 +1.0000 至 +2.9167 个百分点。两个困难场景的判决均无变化。LoRa 使用原生实增益锚点。真实源 IQ 上，新的 WiSig 接入与旧版原生盲恢复输出最大绝对差 2.7×10⁻⁷。

在同一 1,200 包面板上，对上一轮 4,800 步正式版，Clean、低城区和低郊区分别净多判对 25、45、20 包。按日期分层的低城区配对区间为 +1.6667 至 +5.6667 个百分点，低郊区为 +0.0833 至 +3.3333 个百分点。LoRa 的同一 800 包低城区较上轮观测残差版净少 2 包，较 4,800 步归一化正式版净少 4 包。

WiSig 低城区相对 DURA 的固定两半分别净少 9 和净多 9 包。发射机索引 3 的 206 包中，候选判对 58，DURA 判对 108。该类净少 50 包，其余类别合计净多 50 包。低郊区索引 3 净少 49 包，余下各类合计净少 6 包。

历史盲恢复的受扰归档在同一物理包上与本轮直通判决有差异，低城区 11 包，低郊区 3 包。该归档的 Practical 分支成绩未用于同口径互补评分。

## 方法、数据与成本

两侧共用两段观测残差校正和先验实增益。分别从零输出重训两个时域先验、谱增益头及两个观测残差头。保留各自合法固定 R02、R07、强分支和源保护缓冲区。新增训练约束根据源 U 同包 Clean 的冻结默认头软分布确定类别间分差，取两个独立模拟受扰观测中较大的分差不足。固定参数为分差上限 1、支持量稳定项 0.05、附加损失系数 0.25。未用源 U 真 TX、硬伪标签、源 V 或目标数据。

仅当现有保护强度恰为零时切换整条 IQ。LoRa 仍为复数 8,192 点并使用原实增益锚点。WiSig 仍为 2×256 点 I/Q，使用同一源 U 契约从头训练并在源域固定的 Blind 权重。该分支原训练 40,000 步，52,604 个源 U 包参与优化，4,096 个源 U 包用于校准。本轮冻结。LoRa与 WiSig 均由原冻结默认头单独判决实际恢复后 IQ。

| 数据集 | 训练／留出物理包 | 总参数／训练参数 | 训练秒 | CUDA 训练峰值（GiB） | 恢复到默认头 B1 中位／P95（ms） |
| --- | ---: | ---: | ---: | ---: | ---: |
| LoRa | 3,680／160 | 5,352,965／351,688 | 1040.1 | 2.18 | 141.57／149.45 |
| WiSig | 6,000／480 | 6,617,667／351,688 | 688.3 | 0.72 | 298.98／337.12 |

LoRa 复用历史曝光的 800 包固定筛查面板。WiSig 在排除十四个具名筛查面板后的 7,200 包中固定抽取 1,200 包。两个全量基准均有历史曝光。本轮范围为 Clean、两侧低城区及 WiSig 低郊区，结果适用于登记的筛查包。

[实验登记](project:/automation_reports/CV-SincNet/20261203-phase1-unified-r17-guarded-observation-s2026123011-r01/experiment.json) · [LoRa 独立评分](artifact/score/lora/scores.json) · [WiSig 独立评分](artifact/score/wisig/scores.json) · [LoRa 同包父版](project:/local_artifacts/20261203-phase1-unified-r17-guarded-observation-s2026123011-r01/comparisons/lora.json) · [WiSig 同包父版、发射机和日期](project:/local_artifacts/20261203-phase1-unified-r17-guarded-observation-s2026123011-r01/comparisons/wisig.json) · [历史受扰盲恢复闭合检查](project:/local_artifacts/20261203-phase1-unified-r17-guarded-observation-s2026123011-r01/comparisons/blind-practical-complement.json) · [本地真实源波形一致性](project:/local_artifacts/20261203-phase1-unified-r17-guarded-observation-s2026123011-r01/real-archive-smoke/compatibility-proof.json) · [Blind 权重来源](project:/local_artifacts/20261202-phase1-unified-r17-relative-map-4800-formal-s2026122941-r02/clean-hard-gate-replay/portable-frozen-blind/source-lineage.json) · [冻结拟合和两种权重](project:/local_artifacts/20261203-phase1-unified-r17-guarded-observation-s2026123011-r01/readback)
