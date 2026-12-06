# WiSig Practical 源会话稳健训练

## 方法和来源

用两条配对 Practical 和同包 Clean 的冻结 Tri-SIG-TIME SSL F0 默认头软分布，计算相对原强分支的损失差。在合法源接收机会话内更新损失移动均值，每次更新系数 0.08。用温度 0.25 的 softmax 和 35% 的均匀权重，为当前批中每个会话的相对损失加权。该项权重 0.75，Clean 分量权重 2。与原三段 R17 先验目标和先前的软分布保持项联合训练。源会话仅用于训练期聚合，部署只有当前 IQ。

固定源缓存 20261201-phase1-wisig-unified-source-coverage-s2026120369-r02，6,480 包、15 个会话。各侧从首次合法 R17 与实增益共用父版初始化，更新三段 R17 和频带头。固定 R02/R07、原实增益权重和识别器。上个全量版本只在评估按原物理行复用冻结判决。无硬伪标签、真实源 U TX、源 V、目标 IQ、目标真值或目标统计进入训练。AdamW 共 1,200 步，batch 15，学习率先验 0.00003、频带头 0.0008，种子 2026120619。

## 固定筛查和独立评分

从之前本系列未用的登记接收机索引 9 按盲 ID 固定抽取，24,000 包容量，无本系列此前在 20-1 使用的物理包。历史全量已曝光。 index-9 一台接收机，1200 包、种子 2026120619，只测试 Clean 和 practical_low_urban。两侧盲预测均完成后，CPU 独立连接真值。报告强匹配 DURA 和实增益、直通、上一份正式 R17、同包改对改错、两个固定半区、配对区间及可用分组。对匹配 DURA 和实增益分别要求低城区净增至少 12、两个半区各增至少 4、Clean 最多净减 3。通过后才运行全接收机正式七景。

## 执行

N607 GPU 7，至少 8,192 MiB 空闲，FP32 且 TF32 关闭。Git 6898c40222752f41550fae7c408e877cd97f826a。CWD n607-project:/releases/20261202-phase1-wisig-r17-session-risk-s2026120619-r01-release。命令 <host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_source_session_risk_run dispatch n607-project:/releases/20261202-phase1-wisig-r17-session-risk-s2026120619-r01-release/runtime.json。独立输出 n607-project:/runs/20261202-phase1-wisig-r17-session-risk-s2026120619-r01。记录真实源包烟测、会话损失、模型、时延、两景冻结和独立评分。合同、有限梯度、实权重烟测或冻结完整性失败时停止对应 run 并保留材料。
