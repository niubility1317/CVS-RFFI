# WiSig 冻结指纹特征对齐

## 方法

同一信道约束末端融合器。LoRa 固定实增益为主分支，WiSig 固定 R17 后验为主分支。从各自已核验的源端原统一权重和零修正头开始。冻结教师输出的特征做逐维源标准化，再移除最多四个源接收机／日期分组均值方向。用同包源 clean 特征约束两个受扰视图的最终恢复输出，权重 0.5。保留原源 Clean 稳定损失，识别器及默认头冻结。部署只运行恢复器。

## 来源和训练

复用 `20261201-phase1-wisig-unified-source-coverage-s2026120369-r02/legal-source-pairs.pt` 已验证的 6,480 个源 U 包，每包两份合法扰动。教师为各自已验证的冻结 Tri-SIG-TIME SSL F0 原默认头，训练学习新频域实增益头和三段 R17 先验。采用固定分组均匀日程，更新 1080 步，batch 15，种子 2026120389。头和先验的学习率分别为 0.0004 和 0.000025。无源 U 真 TX、硬伪标签、源 V、目标 IQ、真值或统计。

## 测试及晋级

固定接收机 index-7 的 1,200 个物理包。按登记索引选择历史盲面板无交集且容量为 24,000 的首台接收机。固定抽取 1,200 包。历史正式七景已曝光。Clean 与 practical_low_urban 用同一个冻结默认头及同包强对照。全部盲预测固定后独立评分。相对 DURA 和实增益分别要求低城区总净增至少 12 包、两个固定半区各至少 4 包，Clean 净损最多 3 包。

## 执行

N607 GPU 6，预检至少 8,192 MiB。提交 `da6b907772fb522cbc77c46469ec1f5dde40ebc8`，FP32，TF32 关闭。工作目录 `n607-project:/releases/20261201-phase1-wisig-unified-fingerprint-s2026120389-r01-release`。命令 `<host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_unified_fingerprint_run dispatch n607-project:/releases/20261201-phase1-wisig-unified-fingerprint-s2026120389-r01-release/runtime.json`。不可覆盖输出 `n607-project:/runs/20261201-phase1-wisig-unified-fingerprint-s2026120389-r01`。源角色、冻结读出、真实权重烟测、非有限损失或梯度、原生 I/Q 契约或预测不完整时停止 run，保留已有产物。预期产物为面板、日志、冻结权重、时延、两景盲预测及独立评分。
