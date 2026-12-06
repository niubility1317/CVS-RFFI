# Practical 四相位坐标的共用融合修正 r01

**FAILED。** WiSig 四相位合成 128 包触发了原强分支与归档波形一致性断言。LoRa 已完成源域七景预测并保留，WiSig 未生成预测。未启动独立评分，未读取目标数据。

同一批真实源 U 的复放显示，WiSig 原批量 32 与归档波形逐点一致，128 包合批产生最大绝对差 0.000006861。原批量的识别类别与归档逐条一致。r02 逐相位沿用原批量，同一公式、输入输出和一致性阈值，以独立输出目录重跑。原产物保留。

[不可变失败终态](project:/local_artifacts/20261202-phase1-unified-practical-phase-cycle-source-s2026122441-r01/failed-terminal.json) · [真实权重批量复放](project:/local_artifacts/20261202-phase1-unified-practical-phase-cycle-source-s2026122441-r01/wisig-real-batch-reproduction.json)
