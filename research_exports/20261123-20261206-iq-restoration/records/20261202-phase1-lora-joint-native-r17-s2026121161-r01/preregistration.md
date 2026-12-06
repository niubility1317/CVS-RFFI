# lora 从零联合训练的原生实增益 DURA

Practical 路径全部从零初始化。粗恢复用 FFT 逐点正实增益与三层时域残差。R07 同时估计 64 抽头复 FIR、逐点主／镜像系数及一包方差。以同一个当前 R07 和其真实伴随做两段 MAP、每段两次 CG。每段有独立可学先验。不同数据集拟合独立权重。性能消融把已训练模型的粗路径实增益固定为 1，并用同一权重重算 R07 和两段求解。低严重度路径沿用合法旧组件构造观测及 Clean 锚点，另从零训练细节头。旧组件只用于门控与低严重度路径，新 Practical 主干不读取它们的输出和权重。

训练只用 3,840 个合法源 U 及每包两条既有 Practical 与 Clean，数据 20261201-phase1-lora-unified-source-coverage-s2026120361-r02。同包对应输入经过同一实测 RMS 归一。每个视图监督粗恢复、两个先验中心、第一段及末段输出，其中五项权重分别为 0.10、0.20、0.30、0.20、1。合法源 Clean 通过新估计 A 得到接收残差，用于估计作用和校准方差的额外监督，残差实际方差不作为目标输入。损失含相位闭合、谱幅误差和两扰动一致性。学习率 0.0006／0.0007，AdamW，种子 2026121161，batch 24，4 轮、640 步。固定末轮。没有识别器训练指导、TX 标签、伪标签、源 V 或目标用于拟合。R69 只作冻结测试对照。

LoRa 8,192 点 complex64 Full，N210-2 Clean／低城区。固定 600 物理包与上一轮相同，源门控仅对源 Clean 的各接收会话确定。已有整个接收机的历史目标曝光，本轮属于风险筛查。比直通、实增益、DURA、未编辑旧锚与同权重单位增益。晋级要求受扰相对两恢复对照分别净增至少 6 包且两个固定半区各净增至少 2，Clean 各最多下降 1 包。两侧预登记预测均冻结后独立 CPU 才连接真值。满足条件的一侧按总目标补齐七景和各接收机，其他结果留存。协议、资源、数值和冻结失败时终止本 run 并保留产物。

N607 普通账户，GPU 3、0、5、7、6 内按可用显存选一张，至少 10,240 MiB，FP32、TF32 关闭。提交 98396313a245dd39c789c52b8c50cf74ab2cedfe。两个原生宽度的形状、首次梯度、方差和零初始化消融通过聚焦测试。独立 P0/P1 通过。CWD \home\<host-user>\2510044040\CV-SincNet\releases\20261202-phase1-lora-joint-native-r17-s2026121161-r01-release。命令 <host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_joint_native_run dispatch \home\<host-user>\2510044040\CV-SincNet\releases\20261202-phase1-lora-joint-native-r17-s2026121161-r01-release/runtime.json。唯一输出 \home\<host-user>\2510044040\CV-SincNet/runs/20261202-phase1-lora-joint-native-r17-s2026121161-r01。产物包含源拟合、冻结权重、Clean 与登记困难视图盲预测、源 B1 与独立目标评分。
