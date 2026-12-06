# WiSig Practical R17 实增益方向先验

## 候选与对照

保留原 R02、R07、观察方差和三阶段两步 CG。每个频点用原生实增益输出的频谱方向定义一个径向投影。R17 的原 MAP 先验保留，另外对该方向上的恢复分量与原生实增益之间的偏差加软二次惩罚。相对精度为源 Clean 校准给出的本包更新强度乘 min(1, 2v／实增益经 R07 投影后的平均复残差功率)，限制在 0 至 1。该项不直接约束正交响应用的分量。先验源端监督采用含附加项的法方程，仍用原补偿限幅，Clean 仍直接对准合法源 Clean。两侧共用模型和求解算法，仍沿用各自原生输入输出与起点。

两侧从已核验的统一融合父版 20261201-phase1-unified-inherited-fusion-source-s2026120171-r02 启动独立重拟合。种子 2026120619，合法源 U 6,480 包，15 个源接收机会话。使用各自既有两份 Practical 配对模拟观测及 Clean。冻结 R02、R07、原生实增益和 Tri-SIG-TIME SSL F0 原默认头，仅更新实增益段间条件头、R17 三段先验。学习率分别为 0.0008 和 0.00003。原源会话稳健软分布监督保留，无硬伪标签、源 U 真 TX、源 V 和目标数据进入训练。运行时输入仅为当前原生 IQ。固定同上轮的 600 步、批量 30，真实权重源端烟测采用半批量。20 项相关本地检查及独立 P0/P1 复核通过。

## 固定两景筛查

复用 20261202-phase1-wisig-r02-projection-s2026120669-r01 固定的 7-7（登记索引 10） 1,200 包，保持原物理顺序、种子和两半规则。该接收机具有完整数据和匹配盲对照。面板在此前正式全量与上一轮筛查中已有曝光。全部固定 Clean 和 practical_low_urban 两景。方向项开启和关闭共用同一冻结恢复权重、输入和原默认分类头。关闭项只用于归因。两侧全部盲预测固定后，独立 CPU 连接真值，与直通、DURA、实增益、原融合、已正式测试的 R17、上轮 R02 投影读出同包比较。

相对匹配 DURA 与实增益均须低城区净增至少 12 包、固定两半各至少 4 包，Clean 允许净少至多 3 包。设置该界限以免较小样本的单半波动触发全量。保留方向项开关、同包改对和改错、区间及分组差异。达到晋级线再固定全接收机七景测试。

## 执行

精确提交 0ba1e8fae1f2cf268fa76e91d2c2aeea961b6b89。N607 GPU 5，预检空闲阈值 8,192 MiB，FP32，TF32 关闭。CWD n607-project:/releases/20261202-phase1-wisig-r17-directional-prior-s2026120689-r01-release。队列命令 <host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_directional_prior_run dispatch n607-project:/releases/20261202-phase1-wisig-r17-directional-prior-s2026120689-r01-release/runtime.json。独立实验目录 n607-project:/runs/20261202-phase1-wisig-r17-directional-prior-s2026120689-r01。预期真实源烟测、训练日志、冻结模型、B1 时延、开关两景预测和独立 CPU 评分。数据、设备、梯度或冻结产物完整性系统性失败时停止该侧并保留已有记录。
