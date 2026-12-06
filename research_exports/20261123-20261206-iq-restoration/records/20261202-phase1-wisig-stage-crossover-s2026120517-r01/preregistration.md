# WiSig 逐级实增益双面板对照

## 候选和矩阵

20-1 的两个各 1,200 包已评分面板均有历史曝光，两个面板物理包互斥。对照固定为逐级实增益 20261202-phase1-wisig-stage-condition-s2026120469-r01 和逐级校准 20261202-phase1-wisig-stage-trust-s2026120509-r01。复用原两格冻结盲预测，只补双方在另一面板的 Clean 和 practical_low_urban。两份模型的权重和原默认头保持冻结。分析仅比较两个完整冻结版本及其相对直通、原实增益、DURA 的结果。记录同包改对、改错、两半净变及配对区间。该矩阵用于解释两组原结果，延续原晋级条件。

## 执行

N607 GPU 1，至少 8,192 MiB，FP32 且 TF32 关闭。Git 623f07860cea01fb25b9f38022ede031f859b1e2。CWD n607-project:/releases/20261202-phase1-wisig-stage-crossover-s2026120517-r01-release。命令 <host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_stage_crossover dispatch n607-project:/releases/20261202-phase1-wisig-stage-crossover-s2026120517-r01-release/runtime.json。预期输出目录 n607-project:/runs/20261202-phase1-wisig-stage-crossover-s2026120517-r01，每格独立记录源包检查、两景 blind arrays、面板、时延与冻结状态。契约、来源、源包 smoke 或完整性失败即停止该诊断并保留各格产物。两格冻结并核对两份已有对角预测后，独立 CPU 以 CUDA_VISIBLE_DEVICES 为空运行 <host-home>/.conda/envs/CVS-RFFI/bin/python -m experiments.pamf_lora_main.dura_real_gain_stage_crossover score n607-project:/releases/20261202-phase1-wisig-stage-crossover-s2026120517-r01-release/runtime.json，生成 diagnostic-score.json。
