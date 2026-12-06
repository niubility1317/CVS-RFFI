# lora 从两条源扰动学习局部恢复限权

新拟合的时频实增益先验给出新的恢复波形。使用现有 R02/R07 及合法旧锚点，两段均允许 3.5% 以内的原作用与伴随校正。64 点 Hann，32 步长，8 频带，提案相对锚总编辑至多 30%。对每条合法源受扰，用同包 Clean 与旧锚差在本次提案方向上的实投影求出每频带、每帧 [0,1] 的最小二乘权重，功率分母加 0.001 倍锚功率。两条源扰动的较小值作为共同支持目标，较弱响应的频带降权。共同目标停梯度。当期提案与限权后波形均有源恢复损失。

测试的限权网络每次只读取当前包的已知锚点、提案差、原接收差、R07 反投影及方差特征，在同样的时频窗输出 [0,1] 的实权重。对照保留同一次前向的未经限权提案。低严重度仍用单独从零训练的三级 Haar 细节头，源 Clean 会话分位数固定路由。

只用 3,840 个合法源 U 及每包两条既有 Practical 与 Clean，数据 20261201-phase1-lora-unified-source-coverage-s2026120361-r02。本轮所有新参数从零初始化。AdamW 0.0006／0.0007，种子 2026121181，batch 24，3 轮、480 步。目标损失含限权波形保真、同包一致性、未经限权提案和支持权重监督。冻结末步。训练无识别器监督、TX 真值、伪标签、源 V 和目标读取。已成历史的 R69、重训新锚与测试分数未用于拟合。W24 与 Tri-SIG-TIME 保持原默认头。

LoRa 8,192 点 complex64 Full，N210-2 Clean／低城区。固定 600 个物理包，与上一轮的历史风险面板相同。每个数据集一个困难场景。比直通、DURA、匹配实增益、未编辑锚和同权重未限权提案。受扰对两个恢复对照各净增至少 6 包且固定两半各净增 2，Clean 各最多少 1 包。两边固定预测矩阵齐备后由独立 CPU 连接真值。通过者扩到目标已登记完整七景。保留所有失败。协议、数值、资源或冻结故障终止本 run。

N607 普通账户，GPU 3、0、5、7、6 内按可用显存选一张，至少 10,240 MiB，FP32、TF32 关闭。提交 6e7b6de446b8c575245967f72ca54fe1449c465e。双宽度梯度、零权重、同包较小值和幅度验证通过；独立 P0/P1 通过。CWD \home\<host-user>\2510044040\CV-SincNet\releases\20261202-phase1-lora-r17-source-support-s2026121181-r01-release。命令 <host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_source_support_run dispatch \home\<host-user>\2510044040\CV-SincNet\releases\20261202-phase1-lora-r17-source-support-s2026121181-r01-release/runtime.json。唯一输出 \home\<host-user>\2510044040\CV-SincNet/runs/20261202-phase1-lora-r17-source-support-s2026121181-r01。预期产物为训练证明、权重、两景盲预测、源 B1 和独立目标评分。
