# IQ 恢复研究成果与证据

## 已完成的正式比较

下表是各数据集内部使用同一物理包、受扰观测和冻结默认头的同口径结果。六景等权只计六个 Practical 场景。

| 数据集 | 恢复路径 | Clean | 六景等权 | 低城区 |
| --- | --- | ---: | ---: | ---: |
| LoRa Full | W24 E104 直通 | 95.2200% | 74.2850% | 47.7167% |
| LoRa Full | R69 适配 | 95.2200% | 74.1678% | 47.7900% |
| LoRa Full | 原生 8,192 点 Packet U-Net 父版 | 95.2600% | 80.9972% | 60.5133% |
| LoRa Full | 原生 8,192 点实增益 | 95.5467% | 82.2967% | 62.1167% |
| WiSig Main | 直通 | 86.5387% | 70.9864% | 51.6048% |
| WiSig Main | 本域训练实增益适配 | 85.1988% | 67.7865% | 45.7405% |
| WiSig Main | 固定 DURA v1.0 | 86.6155% | 79.3730% | 68.8012% |

LoRa 每景覆盖 30,000 个物理包、15 台未见接收机。WiSig 每景覆盖 168,000 个物理包、7 台未见接收机。实增益强网络包含原生 Packet U-Net 和冻结识别器指导，性能增量须按具体对照归因。WiSig 的本域实增益适配使用其自身源数据和波形训练。两侧正式基准均有历史结果曝光。

[LoRa 实／复增益与同包评分](records/20261128-phase1-lora-raw8192-frequency-quadrature-s2026113037-r01/report.md) · [WiSig 实增益正式对照与谱系](records/20261128-phase1-wisig-realgain-formal-control-s2026114417-r01/report.md) · [WiSig 固定 DURA 正式对照](records/20261128-phase1-wisig-dura-formal-control-s2026114425-r01/report.md)

## 机制诊断

- **LoRa 的完整 R02／R07／R17 适配。** 同一 300 包源面板上，直通和原生 R02、R07、R17 的六景准确率依次为 77.44%、29.22%、51.44%、44.22%。该行是源域结果。在另一项同包等中心窗能量诊断中，把学习方向替换为精确仿真扣噪方向，低城区由 198/300 升至 231/300。配对结果支持使用修正方向和判对变化归因。 [R02／R07／R17 源域逐级评分](records/20261127-phase1-lora-raw8192-r02-r07-r17-s2026113009-r01/report.md) · [等能量方向诊断](records/20261127-diagnostic-lora-raw8192-edit-direction-s2026112559-r01/report.md)
- **WiSig 的接收作用。** 固定 R69 的源 V 消融中，单位作用、只保留 FIR 和完整模型六景分别判对 8,649、9,955、10,194 次，分母为 10,800。方差读出替换也会改变结果。 [WiSig 作用与方差消融](records/20261125-diagnostic-wisig-r69-observation-source-m2-r01/report.md)
- **继承式融合与分组退化。** 逐包作用能量归一化的三次正式重训中，LoRa 六景相对原生实增益分别为 +0.0333、+0.1228、+0.0606 个百分点，WiSig 六景相对 DURA v1.0 分别为 +0.2592、−0.0725、−0.8298 个百分点。WiSig 14-7 低郊区三次均下降逾 7 个百分点。归档中的逐包配对聚合、接收机和发射机分组应与总体数值一并阅读。 [首次正式重训](records/20261202-phase1-unified-r17-relative-map-4800-formal-s2026122941-r02/report.md) · [复验](records/20261203-phase1-unified-relative-map-replication-s2026120371-r01/report.md) · [再复验](records/20261203-phase1-unified-relative-map-retest-s2026120501-r02/report.md)
- **增益传递与后加补偿。** 冻结配对诊断显示，原先验中的幅度修正在两侧通过物理求解的比例明显不同。WiSig 从求解末端补回修正后，低城区和低郊区各净少 16 包。在两侧各自训练的新共同前向上，纯波形 R05 和后续等预算试验仍需同时检查修对、误改和编辑实际生效程度。 [增益传递诊断](records/20261202-phase1-unified-r17-gain-transport-s2026122821-r01/report.md) · [共享模型源域检验](notes/docs/goals/SHARED_IQ_SOURCE_RESULTS_20261203.md)

## 12 月 6 日共享物理残差路线

R116 在两侧各 600 个同包源 V 面板上完成独立三景评分。全包 FFT 版的低城区为 LoRa 48.00%、WiSig 60.50%，分别距本侧最强源对照 −14.83、−24.67 个百分点。分窗 STFT 版也未通过双侧晋级。两者均是源域成绩。下一轮 R117 将有界实系数作用于先验波形在同一物理法方程中的观测残差，并登记同权重关停和等剂量比较。其正式结论需要实际独立评分支撑。

[R116 训练与双侧独立源评分](records/20261206-phase1-shared-innovation-gain-lora-wisig-s2026120541-r116/report.md) · [R117 联合 IQ 恢复设计](notes/docs/goals/SHARED_DURA_REAL_GAIN_20261206.md)

**论文证据边界。** 已有结果支持 LoRa 实增益、WiSig 固定 DURA 的各自收益，以及恢复方向、跨采样接收作用和求解传递的具体作用。归档按登记保留失败和未晋级的统一网络。两侧使用同结构、同训练机制且都达到强基线的正式性能，须由对应的新冻结评分单独证明。

[完整档案入口](README.md)
