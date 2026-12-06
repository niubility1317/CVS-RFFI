# WiSig R17 相关残差似然 Practical 筛查

## 候选与训练协议

保持 原生 256 点 float32 I/Q、冻结 Tri-SIG-TIME SSL F0 默认头、R17 后验起点。使用每包单个有界复数一阶系数描述观测噪声相关性。求解时把两步 CG 使用的回投换为物理伴随接正定精度矩阵，非循环边界，系数模限制为 0.65。正向 R07 信道作用保持可解释；同权重关闭相关似然供消融。两侧采用同一核心，分别拟合权重。复用 R65 的暖初值残差实标量代数。本轮不加载 R69 或其派生恢复权重，其历史冻结预测用于独立对照。

从已核验同契约源冻结父版 20261201-phase1-unified-inherited-fusion-source-s2026120171-r02 初始化，保持 R02、R07 主干和原生实增益冻结。联合更新 R07 点输出与全局头、三个 R17 先验、实增益调节和随机初始化的一阶似然头。固定 6480 个合法源 U 的两组 Practical 模拟观测和同包 clean，种子 2026120869，批量 30，900 步末次冻结。沿用合法冻识别器软分布和既有源会话保护，新增同包 clean 反推的似然系数、R07 残差与噪声方差目标。无真 U TX、硬伪标签、源 V、目标信号或测试统计进入训练、拟合或选模。

## 目标筛查

选择 14-7（index-2） 为已有正式测试最重退化的接收机，在种子 2026120789 的 600 个已登记同包行跑 clean 和 Practical 低城区。面板既有评分曝光，恢复器、默认头与物理行固定后独立 CPU 评分。报告直通、同口径 DURA 与实增益、候选、同权重关闭相关似然、源冻结实增益读出、上一轮逐半包诊断、配对区间和 TX／日期分组。

低城区相对每个匹配恢复对照净增至少 6 包且固定两半各至少增 2 包。Clean 相对强对照最多净减 1 包。通过才进行全部登记接收机完整七景。数据、权重、设备、真实源 smoke 或预测出现系统技术故障时停止本 run，并保留已有产物。

## 发布与产物

Git 960493b6f301f5d4b9d48e6841618c82072057a4。N607 GPU 7，至少空闲 8192 MiB，FP32，TF32 关闭。工作目录 n607-project:/releases/20261202-phase1-wisig-r17-colored-innovation-s2026120869-r01-release。执行 <host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_colored_innovation_run dispatch n607-project:/releases/20261202-phase1-wisig-r17-colored-innovation-s2026120869-r01-release/runtime.json。独立输出 n607-project:/runs/20261202-phase1-wisig-r17-colored-innovation-s2026120869-r01。

本地发布命令 project:/local_envs/phase1-cu128/Scripts/python.exe -m experiments.pamf_lora_main.dura_real_gain_colored_innovation_run publish --repo n607-project:/dura-real-gain-fusion/CVS-RFFI-repo --output project:\local_artifacts\20261202-phase1-wisig-r17-colored-innovation-s2026120869-r01\release --context project:\local_artifacts\20261202-phase1-wisig-r17-colored-innovation-s2026120869-r01\context.json --ssh-config project:/tools/n607_ssh_config --dataset wisig

预期真实源无目标 smoke、零初始化、各训练组件首步梯度、冻结模型与源耗时、同权重消融、两景盲预测和独立评分。22 个聚焦用例通过。
