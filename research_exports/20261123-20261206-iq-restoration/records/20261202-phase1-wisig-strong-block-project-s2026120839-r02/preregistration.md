# WiSig 逐半包观测约束的实增益更新

## 候选与合法来源

两侧在 原生 256 点、float32 I/Q、Tri-SIG-TIME SSL F0 默认头、R17 后验底座 上，使用 R02 和 R07 给出的复线性／共轭信道模型。新共享更新头在 32 个频带为底座、反投影余量与实增益分支相对收到 IQ 的修正生成有符号实系数。修改波形范数限制为底座的 10%。用同一个 R07 正向作用分别计算前、后半包中使残差能量不增加的剂量上界，取较小剂量。全包约束和无约束两个消融取同一拟合权重、提案和上限。

继承已核验的各自同契约源冻结父版 20261201-phase1-unified-inherited-fusion-source-s2026120171-r02，只更新随机初始化的频带头，输出层零初始化。WiSig 固定 DURA v1.0 的祖先涉及历史结果已曝光后的父版指定，固定版只在独立评分作已登记参考。合法未标注源池 6480 包，复用两条 Practical 同包模拟和 clean，使用已经核准的冻结默认头软分布。固定种子 2026120839、批量 30、360 步末次冻结。无 U 真 TX、硬伪标签、源 V、目标信号或统计进入训练、拟合和选模。损失含源 clean 到实际部署输出的软 KL、相对底座的正向损失差、clean 保持、同包 IQ 提案误差和两半残差超限罚。

## 测试、对照和停止规则

选择 14-7 是因为已核对的既有同口径正式测试六景下降在该数据集的多个版本中居前，详见上轮 20261202-phase1-lora-r17-timing-s2026120801-r01 的历史分组依据。以已曝光种子 2026120789 的 600 个固定有序物理包，测 clean 与 Practical 低城区。仅改变候选波形，保留原生信道观测和冻结默认头。两侧全部盲预测及消融固定后，在独立 CPU 侧连真值，报告直通、既有匹配 DURA、实增益、当前候选、同权重两消融、零更新底座及先前同包时移测试；报告配对区间和 TX／日期分组。低城区对每个匹配恢复对照净增至少 6 包，两半各至少 2 包；clean 相对强对照最多净减 1 包。通过才晋级完整七景。系统设施、合法输入、权重、实际源 smoke 或盲预测失败时停止本 run，保留已有产物。

## 发布与产物

提交 5b493385ad1dd8a1874908b82a809baa99f67cfa，GPU 7，至少空闲 6144 MiB，FP32，TF32 关闭。N607 工作目录 n607-project:/releases/20261202-phase1-wisig-strong-block-project-s2026120839-r02-release。执行 <host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_block_projection_run dispatch n607-project:/releases/20261202-phase1-wisig-strong-block-project-s2026120839-r02-release/runtime.json。独立输出 n607-project:/runs/20261202-phase1-wisig-strong-block-project-s2026120839-r02。

本地发布命令 project:/local_envs/phase1-cu128/Scripts/python.exe -m experiments.pamf_lora_main.dura_real_gain_block_projection_run publish --repo n607-project:/dura-real-gain-fusion/CVS-RFFI-repo --output project:\local_artifacts\20261202-phase1-wisig-strong-block-project-s2026120839-r02\release --context project:\local_artifacts\20261202-phase1-wisig-strong-block-project-s2026120839-r02\context.json --ssh-config project:/tools/n607_ssh_config --dataset wisig

预计产物为合法真实源 smoke、原生接口、零初始化和首步梯度证据、冻结权重、两景盲预测、整体单包时延、独立评分及日志。13 个聚焦用例及独立 P0/P1 复核通过。

本次为原方案的技术重试。r01 在真实源 smoke 的归档模块导入层终止，未训练、预测或评分。修复已在新进程通过针对性导入检查和一次定点复核。原权重、种子、样本与阈值无变动。
