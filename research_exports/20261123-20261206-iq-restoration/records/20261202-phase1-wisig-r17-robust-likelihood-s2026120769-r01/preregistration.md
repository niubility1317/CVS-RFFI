# WiSig Practical 双路逐点稳健似然

固定原合法统一融合父版 20261201-phase1-unified-inherited-fusion-source-s2026120171-r02。R02、R07 和原生实增益骨干保留。每段 R17 在同一 R07 下取当前后验与实增益的观测残差平方较小值，五点平滑，按原方差计算有下界 0.25 的稳健精度。每包重新归一至均值 1，再按源 Clean 校准的逐包强度混合回原方差，保持平均精度。仅当前包参与部署。源目标按同一精度在观测域加权后应用 R07 真伴随，保留原阶段先验限幅和 Clean 目标。开关消融复用同一冻结模型和默认头。

从相同合法源 U 的 6,480 个物理包、15 个会话和每包两份已登记 Practical 配对及 Clean 启动。训练 600 步，种子 2026120619，批量 30，更新 R17 三段先验及实增益段间条件头，学习率 0.00003／0.0008。源会话目标沿用原会话风险，冻结 Tri-SIG-TIME SSL F0 只在合法源提供软分布。硬伪标签为 0，无源 U TX 真值、源 V、目标 IQ、标签及统计参与训练。实际源包烟测验证关闭态复现基线、开启态有限且梯度有效。26 项本地检查和独立 P0/P1 复核通过。

固定 8-8，排除 20261202-phase1-wisig-r17-soft-identity-risk-s2026120729-r01 的 1,200 包。从同接收机余下 22,800 包按种子 2026120769 无放回固定 1,200 包。与上一轮物理包不重叠，有历史正式测试曝光。只预测 Clean 和 practical_low_urban，保留开启及同权重关闭输出，全部冻结后独立 CPU 连接真值和已有同包对照。相对匹配 DURA 和实增益各要求低城区净增至少 12 包、两半各净增至少 4 包，Clean 最多净少 3 包。达到已登记门槛再扩展对应数据集全七景。

代码 5d67de5b335a9d04f2286d64453a6012406519e7。N607 GPU 7，FP32，TF32 关闭，空闲阈值 8,192 MiB。执行目录 n607-project:/releases/20261202-phase1-wisig-r17-robust-likelihood-s2026120769-r01-release。队列命令 <host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_robust_likelihood_run dispatch n607-project:/releases/20261202-phase1-wisig-r17-robust-likelihood-s2026120769-r01-release/runtime.json。独立输出 n607-project:/runs/20261202-phase1-wisig-r17-robust-likelihood-s2026120769-r01。预期真实源烟测、拟合及 B1、冻结权重、两景预测和独立分组与配对评分。系统性设备、数据、梯度或冻结产物失败时停止该侧，保留记录。
