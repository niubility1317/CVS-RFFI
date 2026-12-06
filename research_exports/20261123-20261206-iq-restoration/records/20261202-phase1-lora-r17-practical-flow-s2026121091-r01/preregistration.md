# LoRa Practical 条件两步波形恢复

原生 8192 点 complex64，锚点为冻结实增益。初始固定采用合法源归档的 R02／R07、原生实增益、对应三段 R17。两边共用带下采样、对称上采样和跳接的一维卷积网络，使用原IQ、锚点、R02粗恢复、原生实增益和 R07 反投影构造固定条件。Practical 分支从零训练，以源锚点到同包 Clean 的有界复数线性轨迹为监督。25% 的训练轨迹取初始点，其余时间均匀，训练比较速度、可达端点、两次源受扰一致性和相位二阶差分。部署采用时间 0 和 0.5 的两步离散更新，每步限制累计编辑不超过原锚的 15%。频域分解保留实增益分量，正交分量权重 0.5。

低严重度路径用原联合源配方独立初始化并重新训练三级 Haar 细节网络，保留原锚点最粗层。源 Clean 99% 分位上包络决定是否使用该路径，小编辑上限为 2.7%。两侧各以 2026121091 为固定新种子，Practical 随机流独立使用 seed+1。3,840 个合法 U（5 会话），各头 3 轮 480 步，batch 24，合计 960 次更新。源 Clean 与两个合法同包 Practical 受扰输入都在已有源训练角色内。两个新网络训练不读 F、TX 真标签或伪标签、源 V、目标信号、统计和标签。F 只用于真实源无目标检查、冻结预测及源时延。固定末轮权重，特征以 FP32 一次性缓存到主存并逐批送 GPU。

使用 N210-2 的原 600 个盲物理包和顺序，匹配 20261202-phase1-lora-r17-action-crossfit-s2026121071-r02。此前两接收机的全量已历史曝光，因此这是既定风险诊断型筛查。固定同包 Clean 和 Practical 低城区，全部预测冻结后独立 CPU 才读取真值。匹配直通、DURA、原生实增益、同次前向未编辑锚点与历史确切归档。低城区对两个恢复对照分别净增至少 6 包并在两个固定半区各至少净增 2 包，Clean 对两者分别至多少对 1 包。仅符合条件的数据侧启动七景。合法数据、资源、真实源检查、输出及同包对齐失败时停止对应 run 并留存。

N607，GPU 3、0、5、7、6 按单次预检剩余显存最大选一张，至少 10,240 MiB，FP32，TF32 关闭。Git a6a0d7f3dfb790fb520881fee9d0b2f10d78cb6a。10 项聚焦检查和独立 P0/P1 复核通过。CWD n607-project:/releases/20261202-phase1-lora-r17-practical-flow-s2026121091-r01-release，命令 <host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_practical_flow_run dispatch n607-project:/releases/20261202-phase1-lora-r17-practical-flow-s2026121091-r01-release/runtime.json。独立输出 n607-project:/runs/20261202-phase1-lora-r17-practical-flow-s2026121091-r01。预期有真实源检查、冻结权重、拟合和时延、物理面板、两景盲预测、冻结证据和独立评分。
