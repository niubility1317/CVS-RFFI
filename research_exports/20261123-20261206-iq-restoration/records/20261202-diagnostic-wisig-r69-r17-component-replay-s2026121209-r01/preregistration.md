# wisig 实际风险接收机的原恢复机制复核

沿用 14-7（盲标识 index-2）上一轮固定 600 条物理包和同一位置，原生 256 点 Residual Clean／低郊区。R69 与 R17 保持原设定，均按同一冻结 Tri-SIG-TIME 默认头读出。全部目标样本属于既有历史曝光。

二元 R02、R07 和两个后段先验交叉，共 8 组合。R07 含 FIR、主、镜像与本算子的方差；追加两条仅互换方差，方差同时进入先验噪声输入和 MAP 权重。每条组合均两阶段、四次 CG，R17 选择最后两段对齐原 R69 初始化逻辑，另留完整三段原 R17。冻结的原 DURA 与原 R17 必须逐包复现。报告各组合、给定其他项的单轴配对、跨其他项平均的配对区间。

此批只读诊断，拟合、阈值调整、继承、识别器变更和目标前处理适配全部为零。R69 加载仅用于本实验的冻结组件和原对照输出。冻结波形端点统计用于归因，保留各组差异。两边所有预登记矩阵固定后，独立 CPU 再接真值。测试执行错误、历史对照无法复现、任一固定矩阵缺失或判决格式不合时保留产物并停止评分。诊断无需设新的晋级门槛。

N607 普通账户，GPU 1，至少 6,144 MiB。提交 4694267d7eedd70b6d4748c7c967ab60c4914417，独立 P0/P1 和聚焦形状、真值角色、冻结作用及轴向统计检查。CWD \home\<host-user>\2510044040\CV-SincNet\releases\20261202-diagnostic-wisig-r69-r17-component-replay-s2026121209-r01-release。启动 <host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_component_replay dispatch \home\<host-user>\2510044040\CV-SincNet\releases\20261202-diagnostic-wisig-r69-r17-component-replay-s2026121209-r01-release/runtime.json。输出 \home\<host-user>\2510044040\CV-SincNet/runs/20261202-diagnostic-wisig-r69-r17-component-replay-s2026121209-r01。预期产物为真实源权重检查、预固定面板、预测和冻结标记、独立同包配对评分。
