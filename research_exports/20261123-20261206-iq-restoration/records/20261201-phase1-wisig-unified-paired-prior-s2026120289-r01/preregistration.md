# WiSig 双观测联合训练与实际目标筛查

**冻结矩阵**　从源域既定的 UnifiedInheritedFusion 权重开始。冻结 R02、R07、原相位跟踪、粗恢复和原门控。训练原生正实增益头及 R17 三段先验。一个源物理包使用两个独立受扰观测，依据冻结默认头的同包 clean 软分布优化两视图中较困难的一侧，约束两视图的识别分布，并保留原模型在源端可靠样本上的输出。各分支在 clean 上保持对应原分支的 IQ 和默认头分布。前向仍逐包使用相同双分支规则。原门控直通权重达到 0.90 时，改用源域实际选择的较强分支。后者定义为在源 U 的两个固定受扰视图上相对 clean 教师分布平均 KL 较低的分支。

**数据和预算**　只用已核验的同合同源 U 缓存 2,560 包及其合法配对，源教师为 Tri-SIG-TIME SSL F0，教师权重和默认头固定。没有源 U 真 TX、硬伪标签、源 V 或目标进入训练。LoRa 复用既有一份合法 Full 源视图，加用独立命名空间的场景配对。WiSig 两视图按 25 MHz／2,450 MHz residual/post-sync/no-EQ、源合法 RX／日期会话生成。固定 1200 步、batch 20、种子 2026120289。AdamW 的实增益／R17 先验学习率为 0.00006／0.000025，梯度裁剪 1。两侧使用同一损失与代码。

**目标筛查**　在 14-7 的 1200 个物理包使用 clean 与 practical_low_urban。此接收机有已验证的同口径原对照。此外排除本目标已有的 19200 个开发包。历史正式全量已有曝光。对照为直通、原统一版、DURA、匹配实增益及新版两条独立分支。双侧全部预测固定后再独立接入真值。晋级要求对 DURA 和实增益分别满足低城区总净增至少 12 包、各半净增至少 4 包、clean 最多净损 3 包。失败保留且不跑对应完整矩阵；源结果仅供固定权重和源分支推理规则。

**执行**　N607，GPU 7，预检至少 8,192 MiB，CVS-RFFI FP32 且关闭 TF32。工作目录 `n607-project:/releases/20261201-phase1-wisig-unified-paired-prior-s2026120289-r01-release`。命令 `<host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_unified_paired_prior dispatch n607-project:/releases/20261201-phase1-wisig-unified-paired-prior-s2026120289-r01-release/runtime.json`。不可覆盖结果目录 `n607-project:/runs/20261201-phase1-wisig-unified-paired-prior-s2026120289-r01`。预期产出 panel、烟测与训练日志、权重及 fit、两景 screen、时延、独立评分。技术停止条件为数据身份或源路径不符合、非有限损失或梯度、偏离原生 I/Q 形态或预测无法闭合。
Git f5d7c7b2b691109a91607bc5a3e09620643da5b9.
