# 逐包作用能量归一化版 4,800 步正式重训

正式实验已发布到 N607。调度进程和发布产物均已核实。当前等待符合并发约定的 GPU 名额。LoRa 和 WiSig 将各自从新先验与实增益头开始训练，固定第 4,800 步权重，使用冻结识别器的默认头预测全部七景。两侧都完成预测后接入真值评分。

LoRa 延续原生 8,192 点复数 IQ，正式范围为 15 台接收机、30,000 个物理包。WiSig 延续原生 2×256 点 I/Q，正式范围为 Main 的 168,000 个物理包。对照为同一物理包的直通、DURA 与实增益。WiSig 复核 14-7 的六景、低郊区和低城区，LoRa 复核 N210-3、Pluto-2 和 RTL-4 对应的历史风险指标。

候选来自已评分的开发面板。LoRa 的 N210-3 筛查 Clean 持平，低城区相对实增益净少 5 包。WiSig 的 14-7 相对合法 R17 在低城区和低郊区净多判对 34 和 38 包，相对正式 DURA 分别净少 60 和 90 包。两套历史全量已曝光，正式报告将给出排除本次提名面板的敏感性结果。 [提名依据](../20261202-phase1-unified-r17-relative-map-s2026122861-r01/report.md) · [正式登记](project:/automation_reports/CV-SincNet/20261202-phase1-unified-r17-relative-map-4800-formal-s2026122941-r01/experiment.json) · [N607 调度读回](project:/local_artifacts/20261202-phase1-unified-r17-relative-map-4800-formal-s2026122941-r01/verified-queue.json)

The empty queue was retired before training started. The same scientific run continues under [20261202-phase1-unified-r17-relative-map-4800-formal-s2026122941-r02](../20261202-phase1-unified-r17-relative-map-4800-formal-s2026122941-r02/report.md).
