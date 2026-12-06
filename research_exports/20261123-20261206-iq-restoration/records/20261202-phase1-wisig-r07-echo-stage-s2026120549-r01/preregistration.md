# WiSig Practical 的 R07 双侧短回波

## 候选和合法数据

保留原生实增益、R02 粗恢复、R07 参数和三段 R17 的冻结父版权重。当前包基于 R07 对原生参照的估计接收残差，从 -3、-1、+1、+3 原生样点的反射边界差分拟合复回波系数。LoRa 用原实增益作为参照，WiSig 用 R02 粗恢复。回波系数的绝对值和约束为 0.30，使用合法源配对拟合有界迁移因子。修正的真实伴随和前向一起进入全部三段展开。零因子须在真实源包上复现冻结父版。本版实增益频带头独立重训。

复用相同合同源配对缓存 20261201-phase1-wisig-unified-source-coverage-s2026120369-r02 中的 6,480 个 U 包。源组每五包取一，共 1,305 包，用其两条 Practical 受扰／clean 配对拟合复迁移因子；目标为接收重投影误差下降。每包系数均只由当前接收 IQ 推导。冻结 Tri-SIG-TIME SSL F0 原默认头提供同包 clean 软分布。只使用已获授权的源 U，无硬伪标签、源 U 真 TX、源 V、目标 IQ、目标真值或目标统计进入训练或校准。固定 AdamW 0.0008，900 步、batch 15、种子 2026120549。保留 Clean 波形、默认头软分布、两扰动视图一致性和原强分支保持项。固定 DURA v1.0 只作独立评价。

## 筛查矩阵和停止规则

WiSig 20-1 有 24,000 个合法物理包，排除本目标已有五组的 5,000 包后，固定抽取本轮 1,200 包。 历史全量结果已曝光。固定 20-1 的 1200 包，面板种子 2026120549，两景为 Clean 和 practical_low_urban。两侧预测冻结后分别在 CPU 独立连接真值。相对匹配 DURA 及实增益分别要求低城区净增至少 12 包、各半至少 4 包、Clean 最多净减 3 包。报告同包改对改错、置信区间和可用分组，达到阈值才做全接收机七景。数据权限、有限梯度、源烟测或盲预测完整性失败时停止对应 run，保留已有产物。

## 执行

Git 8973123456e8dbf9fc20716cf375e08d0f89e092，N607 GPU 7，空闲至少 8,192 MiB，FP32 且 TF32 关闭。工作目录 n607-project:/releases/20261202-phase1-wisig-r07-echo-stage-s2026120549-r01-release。命令 <host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_stage_echo_run dispatch n607-project:/releases/20261202-phase1-wisig-r07-echo-stage-s2026120549-r01-release/runtime.json。独立输出 n607-project:/runs/20261202-phase1-wisig-r07-echo-stage-s2026120549-r01。记录源校准、实际烟测、训练日志、冻结权重、B1 时延、两景盲预测及独立评分。
