# 最终同结构恢复版本

当前 **PAWR-Net** 的中英文名称、完整双分支结构及冻结权重见 [PAWR-Net 方法定版](PAWR_NET.md)。本页记录前序的纯幅度与直接边际剂量实现。

2026-12-10 用户指定“固定纯幅度方向＋直接边际剂量”为 WiSig 和 LoRa 共用的最终结构。实现为 `packet_dose_ladder.py` 的 `marginal_mean`。两侧使用同一剂量网络和逐档决策，各自装载本侧的恢复基座、纯幅度头、剂量头及门槛。

## 冻结版本

每包由本侧纯幅度头给出修正方向，直接边际网络估计各档相对于前一档的收益。剂量档位为整包接收 IQ RMS 的 0.15%、0.3%、0.6%、0.9% 和 1.2%。每档通过边际门槛和幅度安全约束才继续加量，首档未通过时不施加修正。

- 训练运行 `20261210-phase1-marginal-dose-ladder-lora-wisig-s2026121131-r01`，执行提交 `025d8f099521cec0ff2a4dad4261c70177356c3a`。
- N607 剂量权重分别为该运行的 `wisig/models/marginal_mean.pt` 和 `lora/models/marginal_mean.pt`。两侧剂量头各 11,566 个参数，分别从随机初始化拟合 2,400 步。本侧源域校准分别选中 WiSig 第 2,080 步和 LoRa 第 1,600 步。门槛随对应权重保存。
- 固定纯幅度头分别来自 `20261210-phase1-physical-iq-components-lora-wisig-s2026121107-r01` 的 `wisig/models/gain_project.pt` 和 `lora/models/gain_project.pt`。两个纯幅度头各自从零拟合，分别冻结。

## 单数据集训练核验

| 训练行 | 本侧波形及源域校准 | 冻结基座 |
|---|---|---|
| WiSig | WiSig／ManySig Main 源 U。来自 `20261201-phase1-wisig-unified-source-coverage-s2026120369-r02/legal-source-pairs.pt`，每包 256 个复采样点。720 个物理包拟合，120 个不同物理包校准。 | WiSig 的原 DURA v1.0（R69，含本侧粗恢复和信道估计祖先）、同侧冻结纯幅度头。 |
| LoRa | LoRa Multi-RX 源 U。来自 `20261201-phase1-lora-unified-source-coverage-s2026120361-r02/legal-source-pairs.pt`，每包 8,192 个复采样点。720 个物理包拟合，120 个不同物理包校准。 | LoRa 的正式原生实增益、LoRa 原生 R02／R07、初始化 tracker 时加载的 LoRa W24 恢复权重，以及同侧冻结纯幅度头。 |

核验依据为发布代码、N607 两条拟合命令、冻结日志、checkpoint 元数据及源配对与前端的上游记录。历史统一融合实验目录分别保存两侧生成的源配对。两条拟合各从对应文件消费 `clean`、`left`、`right` 的 IQ 和物理分组元数据。纯幅度头及剂量头拟合均未使用历史联合恢复模型权重或缓存中的教师输出。本版本的冻结识别头用于训练结束后的同侧评测。共享的恢复实现和信道模拟器为代码依赖。两侧训练均未使用另一数据集的训练样本或训练权重。

## 已有证据

两批独立源域复验中，WiSig 相对原 DURA v1.0 净多识别 1／7,200 条，LoRa 相对正式原生实增益净多识别 10／7,200 条。两侧配对 95% 置信区间均跨零。此定版记录固定用户选择的结构和两份现有权重，证据范围为已完成的独立源域验证。

[训练和独立评分记录](../automation_reports/CV-SincNet/20261210-phase1-marginal-dose-ladder-lora-wisig-s2026121131-r01/report.md)
