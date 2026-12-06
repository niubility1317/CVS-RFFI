# WiSig Practical 观测域抑噪

## 固定方法与训练

保存 native float32 [B,2,256]，I、Q 契约。WiSig R02、R07 及三段 R17 先验的原始观测条件不变，三段求解的创新和观测残差读取抑噪 IQ。 两侧以同一 64 点双边 Hann STFT、32 点步长和 8 个频带计算从当前观测到 R07 预测之间的残差。R07 分别预测 R02 粗恢复和原生实增益，取平均作为共同预测。每个时频块中只抑制与共同预测正交的残差，6,553 个新增时频增益参数共享架构、各侧独立从头拟合。增益非负且上限 0.40，单包观测编辑上限 15%。阈值来自源会话 Clean 99% 分位上包络。完整 R02、R07、原生实增益及适用的三段 R17 来自已核验的合法固定父本 20261201-phase1-unified-inherited-fusion-source-s2026120171-r02，祖先和原路径保持。

6,480 个源 U（15 个合法会话） 各用两次合法 Practical 模拟，与原物理包 Clean 配对，训练目标为接收 IQ 减 R07 对 Clean 的观察值。Clean 的参考编辑为零。损失是相对零抑制的观测残差平方变化，各臂平均与差异加权，Clean 惩罚系数 2。冻结模块只做一次事先拟合统计。AdamW，初始学习率 0.001，固定种子 2026120999，每批 96，四轮共 272 步，固定最终轮冻结。F、U_s 真 TX、硬伪标签、源 V、目标 IQ 和目标统计均不参与训练、阈值或选模。

## 筛查和停止

复用 20261202-phase1-wisig-r17-radial-map-s2026120979-r02 的 14-7 600 个盲物理包和顺序，Clean 及 Practical 低城区两景。LoRa 原已排除并行诊断的 480 个旧盲序号。两侧面板及历史全量结果均已曝光，结论限于本轮风险筛查。同一测试数据、输入直通、DURA 及实增益的冻结匹配对照。独立评分使用对应冻结的 W24 或 Tri-SIG-TIME 默认头。两侧全部预测固定后由独立 CPU 评分接入真值。低城区相对 DURA 和实增益分别至少净增 6 包、两个固定半区各至少净增 2 包。Clean 相对两个恢复对照至多净减 1 包。仅达到预登记线的对应数据侧扩大至七景。真实源检查、数据角色、设备、预测完整性失败时停止对应 run 并保留证据。

## 发布

N607 GPU 1，保留其他健康任务。有至少 6144 MiB 可用容量后直接执行。FP32 / TF32 off。Git ecd9d4344bc076f9e76fd09598d199d33e1d7865，11 项本地聚焦测试通过，单次独立 P0/P1 复核通过。真实源 3 包检查和一次小步更新在启动器首段执行。CWD n607-project:/releases/20261202-phase1-wisig-r17-observed-noise-s2026120999-r01-release，命令 <host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_observed_noise_run dispatch n607-project:/releases/20261202-phase1-wisig-r17-observed-noise-s2026120999-r01-release/runtime.json，输出 n607-project:/runs/20261202-phase1-wisig-r17-observed-noise-s2026120999-r01。产物为源权重、拟合成本、两景盲预测、抽样和冻结标记、源单包时延及独立评分。
