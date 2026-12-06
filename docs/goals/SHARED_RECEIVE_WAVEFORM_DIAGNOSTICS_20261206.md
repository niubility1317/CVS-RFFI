# 共享接收波形的冻结诊断与训练分叉

依据用户提供的后续设计，复用 `01538766a` 对应的既有 LoRa 和 WiSig 源域合同。实验 A 先冻结预测、独立评分和核对精确重放，再用实验 B 的共同源 U 起点检验梯度路径。恢复器训练依然不读冻结识别器或 TX 真值。目标七景仍按原双侧科学条件触发。

| ID | 附件位置 | 验收项 | 模块 | 状态与证据 |
|---|---|---|---|---|
| A1 | 三 A1 | 精确单位作用，三个先验、两种精度与解析解/CG2/收敛读出 | receive_waveform_diagnostics.py | verified，双侧各 600 包保留单位先验的原判决 |
| A2 | 二 1、三 A2 | 同粗方向允许完全撤回，旧／新有界最优、学习读出、误改与编辑剂量 | receive_waveform_diagnostics.py | verified，双侧各 120 包三景闭合 |
| A3 | 三 A3 | 只干预末段与首段起全轨迹交叉替换，复现历史 LSMR | receive_waveform_diagnostics.py | verified，R101 和 r03 既有判决逐包重现 |
| A4 | 二 4、三时延 | 同噪声时延校正、中心／边缘、重复覆盖与修正频带能量、方向质量 | receive_waveform_diagnostics.py | verified，时延配对和 WiSig 非零覆盖复核 |
| B1 | 三 B | 共同预训练保存 0/80/160/320，再分叉前端、冻结前端及联合 | receive_waveform_branch_train.py | verified，双侧共同预训练和十条同起点分叉均冻结 |
| B2 | 二 2 | 在联合组比较 W=1、旧时域和改正后的频域损失 | receive_waveform_branch_train.py | verified，定向单音测试和双侧同预算独立评分完成 |
| B3 | 三 B | 源 U 留出 IQ 诊断，预固定各检查点的源 V 七级读出及独立评分，分视图计训练损失 | receive_waveform_branch_eval.py | verified，两侧 19 检查点、270 条结构化训练记录和读出曲线核对完成 |
| C1 | 三 C、四 | 由诊断和分叉确定下一机制 | 实验 B 报告 | verified，LoRa 优先前端保真，WiSig 优先保护反演前原正确包 |
| C2 | 四 | 固定双侧门槛后触发三种子目标七景 | 实验 B 报告 | deferred，两侧全部未达到源域标准 |

本轮将 W 的恒等、时域旧版和频域修正三臂固定在 B2。B1 与 B2 的恒等精度臂保持同一后端设置。三类 B 臂及两个额外精度臂共享同一源 U 第 320 步状态、优化器状态和随机采样序列。

[实验 A 的逐项源域报告](../../automation_reports/CV-SincNet/20261206-diagnostic-receive-waveform-trajectories-lora-wisig-s2026120541-r01/report.md)

[实验 B 的分叉、精度消融与 C 阶段选择](../../automation_reports/CV-SincNet/20261206-phase1-receive-waveform-gradient-branches-lora-wisig-s2026120541-r01/report.md)
