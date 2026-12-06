# WiSig Practical 历史最差接收机时移精修登记

## 候选与源数据

固定共享 R02、R07 和原实增益，以逐点实增益约束 R17 后验。每段二步 CG 复用暖初值的信道残差。新增有界亚采样时移，在最终恢复 IQ 上施加校正，幅值至多 0.35 个原生采样间隔。主分支与关闭时移消融共用单份新权重。候选和匹配对照按各自既有合同输出，当前为 256 点 float32 IQ，冻结 Tri-SIG-TIME SSL F0 默认头。

合法未标注源池 6,480 个物理包，复用登记合同的源侧 Practical 退化与同包 Clean 配对及冻结教师软分布。恢复器继承已核实的同数据集合法来源，R02、R07、实增益和读出器均冻结。训练 600 步、批量 30、单源种子 2026120619，以预先固定末步冻结；目标数据与目标统计不用于训练、拟合或选模。

## 固定的接收机、对照和晋级

本轮固定 14-7（index-2）。历史正式结果中该接收机六景最大下降 10.1625 个百分点，低城区下降 6.7875 个百分点，低郊区下降 12.6208 个百分点。采样空间为该接收机已登记 24,000 个物理包。 复用种子 2026120789 已登记的 600 个有序包，在 clean 和 practical_low_urban 生成配对盲预测。该面板在此前稳健似然诊断中已评分，曝光已知，适用于复核明显退化与筛查，最终正式验收仍需说明历史曝光与剩余预留。报告直通、匹配 DURA、匹配实增益、候选、关闭时移、源端局部输出和上一版同面板稳健似然，同时给出同包纠错、净变化、配对区间及 TX 分组。

低城区相对每个匹配恢复对照净增至少 6 包，固定两半各净增至少 2 包，clean 相对高准确率对照净减少至多 1 包。通过才升级为完整七景。独立评分前固定两侧预测及默认头，不读取目标 TX 真值。数据、权重、设备或预测出现系统技术故障时停止对应 run，保留已有产物。

## 环境、命令和产物

Git bff652f66e24a91314fad9f36959282c9ddc7c23。N607 GPU 7，最低可用显存 8192 MiB，FP32，TF32 关闭。启动路径 n607-project:/releases/20261202-phase1-wisig-r17-timing-s2026120809-r01-release，执行 <host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_timing_refinement_run dispatch n607-project:/releases/20261202-phase1-wisig-r17-timing-s2026120809-r01-release/runtime.json。独立输出 n607-project:/runs/20261202-phase1-wisig-r17-timing-s2026120809-r01。

本地发布命令 project:/local_envs/phase1-cu128/Scripts/python.exe -m experiments.pamf_lora_main.dura_real_gain_timing_refinement_run publish --repo n607-project:/dura-real-gain-fusion/CVS-RFFI-repo --output project:\local_artifacts\20261202-phase1-wisig-r17-timing-s2026120809-r01\release --context project:\local_artifacts\20261202-phase1-wisig-r17-timing-s2026120809-r01\context.json --ssh-config project:/tools/n607_ssh_config --dataset wisig

预期产物为无目标真实源 checkpoint smoke、每侧同设备交错的三路源单包恢复微基准、固定源训练权重与拟合记录、训练后源端恢复＋默认头单包时延、两景盲预测和独立评分。28 个聚焦用例与一次独立 P0/P1 复核已通过。
