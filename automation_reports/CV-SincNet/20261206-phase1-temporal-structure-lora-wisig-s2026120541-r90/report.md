# 短滞后复数关系保护

依据源域反事实中波形噪声误差改善与冻结识别器判决收益不一致的现象，固定两个无标签版本：在 r83 overlap100 同结构与预算上，增加滞后 1、4 点的相邻 IQ 复数积相对误差，权重分别 0.25／1.0。误差同时比较受扰恢复与既有相位对齐、时移参考，以及 Clean 恢复与原 Clean。复数积对每包固定全局相位不敏感，按参考复数积能量归一。两侧用相同公式和权重、各自源 U 模拟配对从零独立训练；不使用 F、TX 标签、目标数据或旧模型教师。

每版 1280 步、batch20、CPU mmap 微批、硬时序门 0.5；LoRa 原生 8192 点，WiSig 原生 256 点。各侧源 V 600 包 × Clean／低郊／低城区预测全部冻结后独立 truth-last，与本侧匹配 r83 overlap100、强源对照和等编辑量比较，报告逐 RX/TX/day 与成本。具体命令、数据、路径、GPU 和停止规则见 experiment.json。

代码 4f77b61e20eb8a006c6be942fc821126f6ae5cdc；固定相位不变性、扰动敏感性、梯度、双输入长度及 CUDA 流式一步更新测试、独立 P0/P1 审查通过；首步真实 checkpoint 无查询 smoke。N607 GPU1/6 可用 8499/9157 MiB，GPU0/3 可用 8433/6123 MiB；匹配父版源评分完成、target_reads=0，run/release 未占用。

## 启动核验

发布包校验和远端编译通过；控制器 PID 4167585、CWD 与命令已核实。两侧真实权重无查询冒烟通过；LoRa PID 4167936／4167935（GPU1／6），WiSig PID 4167943／4167945（GPU0／3）；当前 RUNNING、target_reads=0。

## Source evaluation results

Each side: 600 source-V packets in each of clean, low suburban, low urban. All predictions frozen before independent truth-last scoring; target reads: 0. One model seed.

| Dataset | Variant | Clean % | Low suburban % | Low urban % | Hard vs r83 parent pp [95% CI] | Equal-edit vs parent pp [95% CI] | Train seconds | Peak MiB |
|---|---|---:|---:|---:|---|---|---:|---:|
| lora | temporal025 | 96.67 | 75.67 | 48.00 | -0.17 [-1.08, 0.75] | -0.08 [-0.92, 0.75] | 895.8 | 706.8 |
| lora | temporal100 | 95.50 | 75.83 | 48.00 | -0.08 [-1.58, 1.17] | -0.17 [-1.50, 1.00] | 875.6 | 706.8 |
| wisig | temporal025 | 98.50 | 90.33 | 58.33 | -0.75 [-1.92, 0.42] | -0.50 [-1.67, 0.58] | 211.8 | 107.5 |
| wisig | temporal100 | 98.67 | 90.33 | 58.67 | -0.58 [-1.75, 0.54] | -0.33 [-1.50, 0.71] | 229.2 | 107.5 |

Both arms failed the preregistered dual-side source gate, including strong-control and paired improvement conditions. Hard comparison uses 1,200 paired observations per side; confidence intervals are paired and should not be read as independent seeds. No candidate advances to target evaluation. Both F-free trainings use fresh, separate per-dataset weights and native LoRa 8192 / WiSig 256 IQ.
