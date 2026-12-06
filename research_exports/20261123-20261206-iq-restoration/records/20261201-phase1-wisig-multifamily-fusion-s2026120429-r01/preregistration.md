# WiSig 十类源训练的连续融合

## 方法

两侧共享结构。沿用 DURA R02/R07 估计与 R17 展开，对实增益和 DURA 修正加入逐包置信加权。用原始观测与候选的频带功率、相干性、时域稳定性和物理修正约束估计三个连续权重，分别作用于直通、原实增益输出和经过 DURA 信道约束投影的本轮恢复输出。后一路在 LoRa 以实增益为锚，在 WiSig 以 R17 后验为锚。部署只使用接收 IQ。

## 训练

使用各自合法源 U 缓存 20261201-phase1-wisig-unified-source-coverage-s2026120369-r02 的 6,480 个源包和第一份 Practical 观测。为每包新生成一份其他干扰观测，同源接收机／日期组内均匀轮换九个非 Practical 家族及各强度。仿真仅返回受扰 IQ。两视图占 Practical 一半，其余九族合占一半。使用冻结 Tri-SIG-TIME SSL F0 原默认头软分布及源 Clean IQ，保留原 clean 分支损失并加入 0.35 权重的软排序损失。初始化取各侧原合法统一模型，新增投影频域头零修正，置信头从 0.95 主分支和两个 0.025 权重起步。训练频域头、R17 先验与置信头。固定 1080 步、batch 15、种子 2026120429。AdamW 学习率依次为 0.0004、0.000025 和 0.0008。训练无需源 U 真 TX、硬伪标签、源 V、目标 IQ 或目标统计。

## 目标诊断

沿用 20261201-phase1-wisig-cross-channel-s2026120409-r02 的冻结 IQ 与同包对照。固定 index-7 的 200 个物理包，包含 Clean 和十个较难干扰条件。前版面板已评分曝光，本次是对照诊断。模型固定前只接触源配对和盲面板身份。候选盲预测及复用对照验证后，两侧一起冻结再独立关联真值。按十族等权平均、最差族、Clean、低城区和逐包配对区间评估。原完整七景的验收作为独立阶段。

## 执行

N607 GPU 6，预检至少 8,192 MiB。FP32，关闭 TF32。Git `2d5e4a52ab08b65522f4135696eb273be1989824`。工作目录 `n607-project:/releases/20261201-phase1-wisig-multifamily-fusion-s2026120429-r01-release`。命令 `<host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_multifamily_fusion_run dispatch n607-project:/releases/20261201-phase1-wisig-multifamily-fusion-s2026120429-r01-release/runtime.json`。独立输出根 `n607-project:/runs/20261201-phase1-wisig-multifamily-fusion-s2026120429-r01`。源合同、真实无目标烟测、非有限梯度、原生 I/Q 或复用对照与物理行不一致时停止对应 run，保留产物。
