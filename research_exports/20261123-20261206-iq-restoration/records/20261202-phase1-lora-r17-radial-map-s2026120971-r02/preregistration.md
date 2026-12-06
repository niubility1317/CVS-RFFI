# LoRa Practical 实增益约束 MAP 筛查

## 恢复与来源

LoRa 接口 complex64 [B,8192]，锚点为原生实增益。R02、R07 和全部已加载支路冻结，继承由 20261201-phase1-unified-inherited-fusion-source-s2026120171-r02 与固定实现归档核验。两侧共用保相位的全包频带求解。使用 R07 真实作用、伴随和每包噪声方差，在 16 个独立实增益方向上执行三次 CG。相对频域增益变化限制在 20%，加权后用单个逐包最小残差步限制对观测的一致性。WiSig 用同一固定 R17 中原始前两段，锚定消融输出不加径向修正。LoRa 的锚定消融完全复用冻结原生实增益。

在 3,840 个源 U 包，5 个合法源会话 的认可同包 Clean 及两次合法 Practical 扰动上一次独立源拟合。按源会话 Clean 的 99% 分位上包络加噪声门控。源拟合在两次观测上对 Clean 波形同时优化，拟合 16 个非负缩放系数，两路一致性权重 0.35，Clean 零编辑惩罚 2。识别器、TX 真值、源 V、U 的真类与伪标签均不参与拟合，目标波形和统计全程隔离。LoRa 冻结 W24 E104 及 WiSig 冻结 Tri-SIG-TIME 默认头只用于无目标检查、时延和已冻结预测。

## 固定筛查和停止规则

固定种子 2026120971，在 N210-2 的 2,000 个正式盲序号中剔除 20261202-phase1-unified-practical-priority-rx-s2026122161-r01 已登记的 480 个旧盲序号后，无放回抽 600 包。较早 R17 正式测试的该接收机六景和低城区降幅均最大。 两侧均预测同包 Clean 与 Practical 低城区，两侧历史七景总体评分均已曝光。输入直通、DURA、原实增益使用已验证的匹配盲预测。候选和零增量锚由同次前向取得。两侧预测全部冻结后独立 CPU 连接真值。低城区相对两个恢复对照分别至少净增 6 包，固定两个半区均至少净增 2 包，Clean 最多净减 1 包。仅达标数据侧进入完整七景。依数据容量记录已曝光物理包。遇到非法源权重或输入、真实源检查失败、设备不满足、非有限输出、预测不全或不匹配时停止该 run 并保留产物。

## 发布

N607 GPU 3，空闲至少 8192 MiB，FP32，TF32 关闭。Git 77395b6e27cf25f7283f893890625119c1f00781 已与远端比对。11 项本地聚焦验证通过。首版 P0/P1 静态复核和本次定点复核通过。

执行目录 n607-project:/releases/20261202-phase1-lora-r17-radial-map-s2026120971-r02-release。命令 <host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_radial_map_run dispatch n607-project:/releases/20261202-phase1-lora-r17-radial-map-s2026120971-r02-release/runtime.json。独立输出 n607-project:/runs/20261202-phase1-lora-r17-radial-map-s2026120971-r02。产物含真实源无目标检查、source-fitted 模型、训练成本、源单包时延、两景盲预测、冻结标记和独立评分。

r02 修复 r01 真实源检查发现的缺失 rms 导入。新目录复用同一源输入、配方、采样参数、预登记矩阵和阈值，r01 未运行目标预测。原记录和产物保留。
