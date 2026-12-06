# 同一冻结坐标先验的 LoRa RTL-4 Clean 诊断

RTL-4 的 600 个 Clean 物理包独立评分已核实，状态 **VERIFIED**。候选 91.67%，实增益 92.00%，改对 3 包、改错 5 包，净少 2 包。95% 配对区间为 −1.33 至 +0.50 个百分点。

原融合的正式 Clean 在 RTL-4 相对实增益退化最明显。本次复用先前固定 600 个盲序号、原 native 8,192 点 IQ、冻结 W24 默认头和 N210-2 使用的同一候选权重。训练、阈值拟合和选模均为零。RTL-4 与原面板 N210-2 分属不同接收机，同处有限的历史曝光范围。全部 RTL-4 预测封存后，独立 CPU 从原始测试归档连接真值。历次证据不可合并成新未曝光正式测试。 [先前 RTL-4 风险依据和同包诊断](../20261202-diagnostic-wisig-r69-r17-component-replay-s2026121209-r01/report.md)

## 同包对照

| 对照 | 候选准确率 | 对照准确率 | 改对／改错／净变化 | 两半净变化 | 差值百分点 | 95% 配对区间百分点 |
|---|---:|---:|---:|---:|---:|---:|
| 输入直通 | 91.667% | 91.000% | 9／5／+4 | +2／+2 | +0.67 | -0.50 至 +1.83 |
| 匹配 DURA | 91.667% | 91.000% | 9／5／+4 | +2／+2 | +0.67 | -0.50 至 +1.83 |
| 匹配实增益 | 91.667% | 92.000% | 3／5／-2 | -2／+0 | -0.33 | -1.33 至 +0.50 |
| 同前向未修改实增益锚点 | 91.667% | 92.000% | 3／5／-2 | -2／+0 | -0.33 | -1.33 至 +0.50 |

N210-2 Clean 以同一冻结权重较最高匹配对照净增 2 包、较实增益净增 7 包。RTL-4 对最高实增益少 2 包，TX 2 少 4／58 包，TX 3 多 2／69 包，TX 4 多 1／56 包。该版本 Clean 在 N210-2 的帮助未在 RTL-4 复现。RTL-4 此前细节版在同一面板净少 7 包。 [N210-2 Clean 及 Practical 报告](../20261202-phase1-lora-coordinate-prior-s2026121261-r01/report.md)

## 归档

本次只执行额外 Clean 诊断，保留原低城区筛查失败和正式七景缺项。N607 GPU 5 完成真实权重 no-query smoke、单景预测和冻结，独立真值评分在本机 CPU 完成。

[预登记](preregistration.md) · [启动核实](launch-poststate.json) · [冻结权重所在源训练报告](project:/local_artifacts/20261202-phase1-lora-coordinate-prior-s2026121261-r01/readback/fit.json) · [冻结预测](project:/local_artifacts/20261202-diagnostic-lora-rtl4-coordinate-clean-s2026121271-r01/readback/screen.npz) · [独立评分与逐 TX](artifact/readback/screen-score.json) · [原始时延](artifact/readback/source-b1.json)
