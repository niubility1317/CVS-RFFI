# LoRa Practical 源会话稳健训练

## 方法和来源

用两条配对 Practical 和同包 Clean 的冻结 W24 E104 默认头软分布，计算相对原强分支的损失差。在合法源接收机会话内更新损失移动均值，每次更新系数 0.08。用温度 0.25 的 softmax 和 35% 的均匀权重，为当前批中每个会话的相对损失加权。该项权重 0.75，Clean 分量权重 2。与原三段 R17 先验目标和先前的软分布保持项联合训练。源会话仅用于训练期聚合，部署只有当前 IQ。

固定源缓存 20261201-phase1-lora-unified-source-coverage-s2026120361-r02，3,840 包、5 个会话。各侧从首次合法 R17 与实增益共用父版初始化，更新三段 R17 和频带头。固定 R02/R07、原实增益权重和识别器。上个全量版本只在评估按原物理行复用冻结判决。无硬伪标签、真实源 U TX、源 V、目标 IQ、目标真值或目标统计进入训练。AdamW 共 1,200 步，batch 4，学习率先验 0.00003、频带头 0.0008，种子 2026120611。

## 固定筛查和独立评分

按登记顺序选择不同于 RTL 的第一个有足够样本余量的接收机。排除 evidence 的 800 包，从其余 1,200 包取 800。这 1,200 包属于更早登记的小面板并集，历史小面板和全量均有曝光。 B200 mini-2 一台接收机，800 包、种子 2026120611，只测试 Clean 和 practical_low_urban。两侧盲预测均完成后，CPU 独立连接真值。报告强匹配 DURA 和实增益、直通、上一份正式 R17、同包改对改错、两个固定半区、配对区间及可用分组。对匹配 DURA 和实增益分别要求低城区净增至少 8、两个半区各增至少 3、Clean 最多净减 2。通过后才运行全接收机正式七景。

## 执行

N607 GPU 3，至少 8,192 MiB 空闲，FP32 且 TF32 关闭。Git 6898c40222752f41550fae7c408e877cd97f826a。CWD n607-project:/releases/20261202-phase1-lora-r17-session-risk-s2026120611-r01-release。命令 <host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_source_session_risk_run dispatch n607-project:/releases/20261202-phase1-lora-r17-session-risk-s2026120611-r01-release/runtime.json。独立输出 n607-project:/runs/20261202-phase1-lora-r17-session-risk-s2026120611-r01。记录真实源包烟测、会话损失、模型、时延、两景冻结和独立评分。合同、有限梯度、实权重烟测或冻结完整性失败时停止对应 run 并保留材料。
