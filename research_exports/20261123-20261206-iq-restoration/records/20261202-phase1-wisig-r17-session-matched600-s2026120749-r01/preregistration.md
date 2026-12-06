# WiSig Practical 600 步原会话风险配对对照

同预算对照为 20261202-phase1-wisig-r17-soft-identity-risk-s2026120729-r01。从相同已核验的原统一融合父版 20261201-phase1-unified-inherited-fusion-source-s2026120171-r02 启动，沿用源 U 6,480 包、15 个会话、同包两份 Practical 模拟及 Clean、实际训练种子 2026120619、600 步、批量 30。原段间实增益条件头和三段 R17 先验更新，学习率 0.0008／0.00003。冻结 R02、R07、原生实增益及 Tri-SIG-TIME SSL F0 默认头。训练只把软身份版本的附加会话内身份权重换回原会话风险。保留原阶段 MAP 目标、双视图、Clean 和合法源教师软分布。硬伪标签为 0，无源 U 真 TX、源 V、目标 IQ、目标真值及统计参与拟合或选模。无跨候选权重初始化。

完整复用已冻结的 8-8 1,200 包面板，种子 2026120729，保留原行顺序。范围为 Clean 和 practical_low_urban，历史曝光包含此前正式与软身份两景。新对照两侧盲预测都固定后才独立接入真值，配对报告软身份候选相对同预算对照的改对、改错、固定两半和不确定性，并与已有 DURA、实增益和直通配对。按预先沿用的实际判决规则，新增固定原会话版本若相对 DURA 和实增益低城区均净增至少 12 包、两半各至少 4 包、Clean 最多净减 3 包，才可扩展其对应数据集的七景。

提交 dcc739773a3cca8c3d04f74f4ef8cf71198d3120。25 项本地相关检查和独立 P0/P1 复核通过。N607 GPU 0，RTX 3090，FP32，TF32 关闭，空闲阈值 8,192 MiB。LoRa 沿用软身份组 GPU 1，WiSig 因 GPU 5 空闲不足改用同型号 GPU 0。执行目录 n607-project:/releases/20261202-phase1-wisig-r17-session-matched600-s2026120749-r01-release。队列命令 <host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_soft_identity_risk_run dispatch n607-project:/releases/20261202-phase1-wisig-r17-session-matched600-s2026120749-r01-release/runtime.json。独立输出 n607-project:/runs/20261202-phase1-wisig-r17-session-matched600-s2026120749-r01。预期源烟测、拟合日志、模型与 B1 时延、两景独立评分。系统性设备、数据契约、源烟测、梯度或预测完整性失败时停止该侧并保留产物。
