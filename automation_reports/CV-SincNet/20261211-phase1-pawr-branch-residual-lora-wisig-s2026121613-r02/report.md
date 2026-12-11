# PAWR-Net 互补残差训练的 LoRa 单侧恢复

原运行的 LoRa 行在源域分组阶段退出，未更新权重。查到现合同中有 1,080 条未曝光源域 U。LoRa 单侧恢复保留其中两套各 450 个物理包，复用 1589 的 1,800 个物理拟合包与 360 个 IQ 校准包，旧拟合和校准与新留出的物理交集为零。四个局部头以同样结构和配对 IQ 损失各拟合 2,800 步。代码为 `aec4afd2c5daefc39ba85bfd7d94735c38039037`。N607 LoRa 的进程、权重、两份留出结果和结束标记均核实。

完整方法、原 DURA v1.0 和正式原生实增益基线，以及 WiSig 与 LoRa 的联合比较放在 [两侧合并结果](../20261211-phase1-pawr-branch-residual-lora-wisig-s2026121613-r01/report.md)。本侧配对明细与执行记录分别见 [LoRa 结果](lora-source-u.json) 和 [执行事件](events.jsonl)。
