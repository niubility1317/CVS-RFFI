# WiSig Practical R17 三段先验训练

## 结构和假设

使用与部署相同的 R07 观测方程，在合法源配对上推导 R17 三次 MAP 的先验目标。源 clean 为 c，当前受扰观测为 y，源先验中心为 c 加上按先验尺度和观测方差修正的 A 伴随残差 A*(Ac−y)。补偿范数上限为 c 范数的 22%，clean 输入直接取源 clean。三段先验匹配权重为 0.15／0.30／0.55，总权重 0.50，clean 先验误差使用组内权重 0.15。合并双视图一致、Clean 与原强分支保持、原冻结默认头软分布损失。从逐级实增益框架的合法原始父版初始化，更新三段 R17 先验和新增实增益频带头。保持原 R07、R02、原生实增益和识别器权重。部署仅使用当前包，源 clean 不进入部署输入。

## 来源和预算

合法源缓存 20261201-phase1-wisig-unified-source-coverage-s2026120369-r02 包含 6,480 个源 U 各两条 Practical 和对应 clean。授权来自共用恢复项目的源教师例外。使用 Tri-SIG-TIME SSL F0 原默认头的软分布，无硬伪标签、源 U 真 TX、源 V、目标 IQ、目标真值或目标统计。继承权重来自 20261201-phase1-unified-inherited-fusion-source-s2026120171-r02 的同合同冻结父版。学习率为先验 0.00003、频带头 0.0008，AdamW，固定 1,200 步、batch 15、训练种子 2026120589。保留源观测校准用于逐包修正强度，同前版的 Clean 保持规则。DURA v1.0 仅作为独立匹配评价。

## 独立评分和晋级

固定 WiSig 20-1。该接收机有 24,000 个物理包，排除本目标已有 6 组的 6,200 包后，另抽 1,200 包。 历史完整矩阵已有曝光。筛查面板种子 2026120589，20-1 的 1200 包 Clean 和 practical_low_urban。都完成盲预测并固定后独立 CPU 连接真值。相对 DURA 和实增益分别要求低城区总净增至少 12 包，两半各至少 4 包，Clean 最多净减 3 包。记录同包改对、改错、配对区间、TX 和可用日期。通过后才为该数据集启动全接收机七景。

## 执行

N607 GPU 7，空闲至少 8,192 MiB，FP32、TF32 关闭。Git 5cbd656aeb0718f4e96cf7f5b9db3bbb29af1b87。CWD n607-project:/releases/20261202-phase1-wisig-r17-prior-target-s2026120589-r01-release。命令 <host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_stationary_prior_run dispatch n607-project:/releases/20261202-phase1-wisig-r17-prior-target-s2026120589-r01-release/runtime.json。独立输出 n607-project:/runs/20261202-phase1-wisig-r17-prior-target-s2026120589-r01。如合同不符、真实源包烟测、各先验有效梯度或冻结预测完整性失败，停止该 run 并保留产物。预期源烟测、训练日志、冻结权重、源包 B1、两景盲预测与独立评分。
