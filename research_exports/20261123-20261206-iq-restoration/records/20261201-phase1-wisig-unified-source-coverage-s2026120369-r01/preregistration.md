# WiSig 分组源训练与软排序保持

## 方法

沿用信道一致性约束版的骨架、原生 I/Q、实增益双方向修正和逐包信道残差上界。仍从已核验的源端原统一版和零修正头开始训练。LoRa 实增益和 WiSig R17 后验作为固定主分支。

## 合法源训练

覆盖 15 个源接收机／日期组合，每组 432 个合法源 U 包，总计 6,480 个。2,560 个既有合法训练 U 包保留，新增 3,920 个，排除其他已登记源 U 面板。每包两份受扰观测与同包 clean，按源组轮换。WiSig 全部源包使用按合法源接收机／日期会话生成的 25 MHz／2,450 MHz residual/post-sync/no-EQ 观测。以各自冻结 Tri-SIG-TIME SSL F0 原默认头的软分布指导恢复。原双视图损失加软类别成对排序损失，受扰和 clean 权重分别为 0.35 和 0.75。只更新频域头和三段 R17 先验。AdamW 头／先验学习率 0.0004／0.000025，权重衰减 0.0001，剪裁 1。固定 1080 步、批大小 15、种子 2026120369。无硬伪标签、源 U 真 TX、源 V、目标 IQ、标签或统计。

## 目标两景与晋级线

根据剩余覆盖与匹配对照固定 14-7，共 1,200 个物理包。排除本目标在该接收机既有的 22,800 个开发包。历史全矩阵已评分曝光。预测 Clean 及 practical_low_urban，全部预测冻结后独立接入真值，按包与输入直通、原统一版正式归档、DURA 及实增益对照比较。对 DURA 与实增益分别要求低城区总净增至少 12 包、两半各至少 4 包、Clean 最多净损 3 包。

## 执行

N607 GPU 7，启动预检至少 8,192 MiB。FP32、TF32 关闭。提交 `60142dc87a845b1b0d4a3cce8a2c66b49b1d31f7`。工作目录 `n607-project:/releases/20261201-phase1-wisig-unified-source-coverage-s2026120369-r01-release`。命令 `<host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_unified_source_coverage_run dispatch n607-project:/releases/20261201-phase1-wisig-unified-source-coverage-s2026120369-r01-release/runtime.json`。不可覆盖输出目录 `n607-project:/runs/20261201-phase1-wisig-unified-source-coverage-s2026120369-r01`。源合同或分组不符、真实无目标烟测失败、非有限损失或梯度、原生 I/Q 契约或两景预测不完整时停止该 run，保留产物。产物包括合法源配对缓存、冻结权重、进程与训练日志、预测和独立评分。
