# 源域固定阈值误触发对照

同侧源 U/V 固定面板及冻结 r79 时序头，预先固定 0.5、0.75、0.9 三个统一阈值，两侧同规则；记录无时移误触发与已知模拟时移检出数，以及源 V 高相干正向峰的描述性一致数。只变本诊断读出，不改变训练与历史权重；无 TX 真值、目标读取或识别器调用。时序输出来自源 U 训练池的固定样本。

LoRa 原生 8192 点，WiSig 256 点，各侧两 CPU 线程；代码 5b7eadd572dda3eeae2ce55e44b6a646a9713d23。父 r79 已 SOURCE_SCORED 且 target_reads=0，远程根目录未占用；阈值边界定向测试、同路径真实权重无查询 smoke 和独立 P0/P1 审查通过。命令、环境、路径及失败停止规则见 experiment.json。

## 低城区源 U 固定样本

| 数据集／模型 | 阈值 | 无时移误触发（297 包） | 有时移检出（303 包） |
|---|---:|---:|---:|
| lora / pretrain_joint | 0.50 | 40 | 236 |
| lora / pretrain_joint | 0.75 | 16 | 216 |
| lora / pretrain_joint | 0.90 | 3 | 188 |
| lora / pretrain_frozen | 0.50 | 69 | 272 |
| lora / pretrain_frozen | 0.75 | 30 | 229 |
| lora / pretrain_frozen | 0.90 | 10 | 211 |
| wisig / pretrain_joint | 0.50 | 5 | 184 |
| wisig / pretrain_joint | 0.75 | 0 | 161 |
| wisig / pretrain_joint | 0.90 | 0 | 135 |
| wisig / pretrain_frozen | 0.50 | 21 | 214 |
| wisig / pretrain_frozen | 0.75 | 5 | 182 |
| wisig / pretrain_frozen | 0.90 | 0 | 161 |

提高阈值在同一模拟样本上减少误触发，同时减少时移检出。例如联合版 LoRa 的 0.5→0.75 对应 40→16 次误触发和 236→216 次检出，WiSig 为 5→0 和 184→161。低郊区与源 V 描述性峰统计见 timing-rates.json。阈值结果来自训练池面板，不代表目标准确率；是否改善识别需要独立源 V 同包对照。CPU 诊断状态 COMPLETE，target_reads=truth_reads=0。
