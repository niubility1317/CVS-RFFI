# WiSig Practical 交错信道修正与多尺度 Clean

## 候选与权重来源

原生 float32 [B,2,256]，I 后 Q，锚点保留冻结的完整三段 R17。父模块来源沿固定合法归档 20261201-phase1-unified-inherited-fusion-source-s2026120171-r02，R02、R07 及适用的原分支被冻结。Clean 路径按前一轮的联合多尺度源配方重新独立初始化和训练，种子 2026121079。前三个 Haar 层从 Clean 与两次模拟 Practical 的同包视图学习，使用复数点误差、相位二阶差分、同包一致性与 Clean 小编辑约束。只有当前包的 R07 相对噪声严重度不超过合法源 Clean 的上包络时，使用本路径和 2.7% 相对编辑上限。

Practical 路径从 R07 对粗恢复和原生实增益的整包预测均值出发。把包分为 16 个交错等长块，固定直项和共轭项的滞后 -2、0、2。分别对奇偶块残差行做复岭回归，岭系数 0.20，双向交叉检查另一组的平均残差及共同方向，用可安全采用的较小步长。参考信号取自整包当前观测，两个拟合折的残差行互斥。系数绝对和上限 0.18。另用合法源的两次受扰及其同包 Clean 拟合一个非负全局收缩系数。恢复端以相同先验和初值，对有／无校正 R07 作用各做两次 CG，取输出差作为更新。Practical 使用复数 IQ 修正。相对幅度限制 8%。目标部署只运行逐包临时物理估计，跨包权重、阈值和全局收缩保持源域冻结。

6,480 源 U、15 个源会话、每批 96、三轮 204 步。AdamW 0.0006，固定最后一轮。训练及阈值校准不用 F、TX 真值或伪标签、源 V、目标信号及目标统计。权重为已核验冻结物理父分支、新训 30,537 个细节参数和一个源拟合收缩系数。训练和预测共享原始观察构造。

## 盲筛查

沿用 20261202-phase1-wisig-r17-split-detail-s2026121049-r01 的 14-7 600 个盲物理包和顺序，历史上两接收机完整样本均曾曝光。这次使用同一份两景面板比较新方法、新权重与原锚点，完备盲预测冻结后独立 CPU 才接入真值。沿用原 W24／Tri-SIG-TIME 默认头，匹配直通、DURA 与实增益。预登记门槛为低城区对两个恢复对照分别净增至少 6 包且两半分别净增至少 2 包。Clean 相对两者分别允许至多少 1 包。只扩展达到门槛的数据侧。真实源、权重来源、资源、输出完整或物理对齐失败时结束对应 run 并保留已有产物。

## 执行

GPU 1 可用至少 6,144 MiB，FP32、TF32 关闭，单数据侧只允许一名 fit／predict worker。Git 158e6e0a9bebe39b23333e28e630a129db96af30，11 项聚焦检查与独立 P0/P1 复核通过。CWD n607-project:/releases/20261202-phase1-wisig-r17-action-crossfit-s2026121079-r01-release，命令 <host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_action_crossfit_run dispatch n607-project:/releases/20261202-phase1-wisig-r17-action-crossfit-s2026121079-r01-release/runtime.json。独立输出 n607-project:/runs/20261202-phase1-wisig-r17-action-crossfit-s2026121079-r01，保留真实源检查、模型和训练成本、源时延、两景盲预测、冻结标记及独立评分。
