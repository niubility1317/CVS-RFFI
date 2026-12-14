# LoRa 实增益与 PAMF 交叉识别诊断

## 预登记

E108 无增强、E112 增强、历史增强 E104，固定 2026092702。当前时延校正＋实增益、同权重原始时间轴、历史正式实增益。无增强补齐 DURA 与强制 PAWR，原门控按冻结的决策逐包复原。

复用同包直通与已完成强制测试。只做冻结推理，历史权重只用于对照。

plain_dura、plain_gain、plain_forced、plain_native、plain_history、sat_native、sat_history、old_gain、old_history。15 台接收机，每景 30,000 包。全部冻结后独立读取真值，按原顺序做配对识别和净纠错。已曝光目标集，不用目标结果调参。

- d8c44a3d5a3f4173c82e8711cd73651f5025f928，/home/szu2070436088/2510044040/CV-SincNet/releases/20261214-phase1-lora-pawr-cross-s2026092702-m9-r01-release，/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python FP32 TF32 off; local C:/Users/lh594/.conda/envs/ssr-gpu/python.exe。
- C:/Users/lh594/.conda/envs/ssr-gpu/python.exe -X utf8 - < E:/type10-7/local_artifacts/20261214-phase1-lora-pawr-cross-s2026092702-m9-r01/publish.py。本地 E:/codex/home/worktrees/lora-five-20261213/standard_ce_baselines_20261010。
- N607 0–7，各卡最多 1 个本任务，已有训练计入两进程。可用显存至少 6500 MiB。真实源 smoke 失败、协议/输入不符、非有限值、缓存或 worker 技术失败时停止派发并保留已有结果，健康进程自然完成。无性能停止或重排。
- /home/szu2070436088/2510044040/CV-SincNet/runs/20261214-phase1-lora-pawr-cross-s2026092702-m9-r01。本地 E:/type10-7/local_artifacts/20261214-phase1-lora-pawr-cross-s2026092702-m9-r01，独立评分 C:/Users/lh594/.conda/envs/ssr-gpu/python.exe -X utf8 -m experiments.pamf_lora_main.pawr_transfer_score E:/type10-7 "G:/SAVE/数据集/F_Research_20261126/FULL wisig/Radio Frequency Fingerprint LoRa Dataset With Multiple Receivers" 20261214-phase1-lora-pawr-cross-s2026092702-m9-r01。
- 已检查错误输入与矩阵。独立 P0/P1 检查后发布，首步执行真实模型无目标检查。

实际在源检查中止，E104 的 ChirpResponse 构造依赖版本冲突，零目标预测。r02 修复后接替。
