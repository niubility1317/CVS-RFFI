# WiSig 关闭 R07 回波的同包诊断

固定 20261202-phase1-wisig-r07-echo-stage-s2026120549-r01 的原已经曝光的 20-1 面板，1200 个物理包，Clean 和 Practical 低城区。复用原模型严格加载的整个冻结 checkpoint，包含实增益头、原 R02/R07/R17、源校准参数及回波因子。实验只把观测算子切回原 R07。两个数据集的原预测和禁用回波预测都固定、物理行一致后才由独立 CPU 评分。报告回波开启相对关闭的逐景改对改错、配对区间和原匹配对照。诊断沿用原结果曝光和晋级状态。

N607 GPU 7，启动至少 8,192 MiB。Git c9d80919161a244ad54fcb1ece1a4c573c95c015。CWD n607-project:/releases/20261202-phase1-wisig-r07-echo-ablation-s2026120559-r01-release。命令 <host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_stage_echo_ablation dispatch n607-project:/releases/20261202-phase1-wisig-r07-echo-ablation-s2026120559-r01-release/runtime.json。独立输出 n607-project:/runs/20261202-phase1-wisig-r07-echo-ablation-s2026120559-r01。记录真实源烟测、两景冻结预测及独立评分。运行出现数据/权重合同、源包烟测、设备或预测完整性错误时停止当前 run，保留产物。
