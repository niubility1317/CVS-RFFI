# WiSig Practical 软身份会话风险

## 候选、源权限与固定预算

沿用原统一融合合法父版 20261201-phase1-unified-inherited-fusion-source-s2026120171-r02。保留原生实增益、R02、R07、源观测保护和三段 R17。沿用两侧原生输入输出，只更新跨段实增益条件头和 R17 三段先验。固定合法源 U 6,480 个物理包、15 个接收机会话、同包两份既有 Practical 配对观测和 Clean。冻结 Tri-SIG-TIME SSL F0 及其原默认分类头。600 步、训练种子 2026120619、批量 30，条件头与先验学习率分别为 0.0008、0.00003。

使用源 Clean 教师的完整 6 维软分布作为训练时的软归属。每个会话维护 Practical 相对合法强分支损失的软身份加权移动均值，收缩至同会话均值。身份倾斜乘子经指数换算限制在 0.5 至 2，再按同会话当前样本平均权重归一。身份权重只直接作用于 Practical 的额外损失，Clean 保持项仍进入会话级处理。EMA 速率 0.08、温度 0.25、会话稳健比例 0.65、损失权重 0.75，保留原 Clean 保持和阶段先验目标。仅助训时用软教师，硬伪标签为 0。训练不读取源 U 真 TX、源 V、目标 IQ、真值及统计。部署只读取当前原生 IQ。24 项本地相关检查及独立 P0/P1 复核通过。

## 固定两景筛查

按覆盖完整、合法匹配对照可用、与最近筛查接收机不同的规则，固定 登记索引 11。从其登记的 24,000 个物理包按种子 2026120729 无放回抽取 1,200 包。该面板受历史正式测试曝光，与最近 RTL-8／7-7 面板接收机不同。每包各评 Clean 和 practical_low_urban，沿用已登记原始 IQ、信道观测与默认头。先固定两侧盲预测，再独立连接真值比较直通、DURA、实增益、原统一恢复以及已正式评估的 R17。保留发射机、可用日期、配对不确定性及同包改对和改错。

相对 DURA 和实增益分别要求低城区净增至少 12 包、固定两半各净增至少 4 包，Clean 最多净减 3 包。达该门槛后才扩展该数据集的全接收机七景。

## 发布

Git fe7cd77ab815ba847aa511c90a884d9fd065228b。N607 GPU 5，空闲最少 8,192 MiB，FP32，TF32 关闭。执行目录 n607-project:/releases/20261202-phase1-wisig-r17-soft-identity-risk-s2026120729-r01-release。队列命令 <host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_soft_identity_risk_run dispatch n607-project:/releases/20261202-phase1-wisig-r17-soft-identity-risk-s2026120729-r01-release/runtime.json。独立目录 n607-project:/runs/20261202-phase1-wisig-r17-soft-identity-risk-s2026120729-r01。期望真实源烟测、训练日志、冻结权重、B1 时延、两景盲预测和独立 CPU 评分。系统性数据、设备、梯度或预测完整性失败时停止该侧并保留已有产物。
