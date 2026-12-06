# lora 局部时频实增益先验

从零拟合共用两段的局部实权重网络和低严重度细节头，两数据集参数独立。64 点 Hann 窗、32 点步长、8 个频带。同包锚、接收、R02、原实增益、R07 反投影、前段增量及锚的正交分量组成七种复数方向。每个方向的局部实增益绝对值至多 0.35，提出的波形增量最多为锚 RMS 的 28%。每段使用原 R07 及伴随求两次 CG，只接受不超过锚 RMS 的 3.5% 的额外更新；最终总编辑上限 30%。同权重消融关闭该额外位移，保留同一先验和 R07 反投影输入。低严重度路径沿用从零训练的三级 Haar 细节头，源 Clean 逐会话 99% 分位上包络决定分流。

LoRa 原生 8,192 点 complex64 Full、原实增益锚。冻结 R02/R07 及既有锚来源 20261201-phase1-unified-inherited-fusion-source-s2026120171-r02。合法源 U 共 3,840 包，来源 20261201-phase1-lora-unified-source-coverage-s2026120361-r02，每包既有两个合法 Practical 视图和同包 Clean。种子 2026121141，3 轮，batch 24，AdamW 学习率 0.0006／0.0007。末轮权重固定。损失含相对波形误差、局部对数幅度、相位闭合和两扰动恢复一致性；Clean 支路沿用注册的波形细节损失。训练无 F、TX 标签、伪标签、源 V 和目标访问，W24 和 Tri-SIG-TIME 原默认头只用于冻结测试。

既有风险物理包各 600 条，LoRa N210-2 的 Clean／低城区，WiSig 14-7 的 Clean／低郊区。WiSig 低郊区依据既有 1,200 和 4,800 步版正式结果中 14-7 最大单景退化固定。每侧只使用一个受扰场景，同一物理行比直通、DURA、实增益、未编辑锚和同权重去掉额外 CG。历史已全量访问，均属于风险诊断面板。受扰场景对两个固定恢复对照分别净增至少 6 包且固定两个半区各至少净增 2，Clean 对二者最多分别少 1 包。两侧各自判定并沿本目标正式七景协议扩展达线者。独立 CPU 在两侧各自已登记的两景都冻结后才读各自真值。

N607 普通账户，GPU 3、0、5、7、6 中单次预检按空闲显存选一张，至少 10,240 MiB，FP32，TF32 关闭。代码 d0fa8b2fbeb8f339024c657ed63e590fe43d1322。通过两个原生宽度零修正、梯度、限幅及跨数据集错误矩阵拒绝检查。独立 P0/P1 通过。工作目录 \home\<host-user>\2510044040\CV-SincNet\releases\20261202-phase1-lora-r17-windowed-prior-s2026121141-r01-release，启动命令 <host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_windowed_prior_run dispatch \home\<host-user>\2510044040\CV-SincNet\releases\20261202-phase1-lora-r17-windowed-prior-s2026121141-r01-release/runtime.json。唯一输出 \home\<host-user>\2510044040\CV-SincNet/runs/20261202-phase1-lora-r17-windowed-prior-s2026121141-r01。真实权重检查、显存、数据协议或数值失败时停止对应 run，保留已产生数据。输出为权重、拟合记录、配对预测、源 B1 和独立真值评分。
