# 原版 PAWR-Net V18 七景复验

## 预登记

沿用 2323 原版 LoRa 冻结推理，包括全部上游决策与直通条件。每包同一输出接入三套同种子 PAMF。

仅历史冻结恢复器比较，2026092702 E104、E108 和 E112。无训练、无重选。

plain_original、sat_original、old_original。15 台接收机，每景 30,000 包。全部冻结后独立读取真值，按原顺序做配对识别和净纠错。已曝光目标集，不用目标结果调参。

- 0a4f8a3cfc0f4dd23d898506559f2be9c5403796，/home/szu2070436088/2510044040/CV-SincNet/releases/20261214-phase1-lora-pawr-original-s2026092702-m3-r01-release，/home/szu2070436088/.conda/envs/CVS-RFFI/bin/python FP32 TF32 off; local C:/Users/lh594/.conda/envs/ssr-gpu/python.exe。
- C:/Users/lh594/.conda/envs/ssr-gpu/python.exe -X utf8 - < E:/type10-7/local_artifacts/20261214-phase1-lora-pawr-original-s2026092702-m3-r01/publish.py。本地 E:/codex/home/worktrees/lora-five-20261213/standard_ce_baselines_20261010。
- N607 0–7，各卡最多 1 个本任务，已有训练计入两进程。可用显存至少 6500 MiB。真实源 smoke 失败、协议/输入不符、非有限值、缓存或 worker 技术失败时停止派发并保留已有结果，健康进程自然完成。无性能停止或重排。
- /home/szu2070436088/2510044040/CV-SincNet/runs/20261214-phase1-lora-pawr-original-s2026092702-m3-r01。本地 E:/type10-7/local_artifacts/20261214-phase1-lora-pawr-original-s2026092702-m3-r01，独立评分 C:/Users/lh594/.conda/envs/ssr-gpu/python.exe -X utf8 -m experiments.pamf_lora_main.pawr_transfer_score E:/type10-7 "G:/SAVE/数据集/F_Research_20261126/FULL wisig/Radio Frequency Fingerprint LoRa Dataset With Multiple Receivers" 20261214-phase1-lora-pawr-original-s2026092702-m3-r01。
- 已检查错误输入与矩阵。独立 P0/P1 检查后发布，首步执行真实模型无目标检查。

## 独立评分

完整调用原 V18 的原始边际剂量读出，包含历史同域双分支、参考比较器、修正网络与直通保护。三套冻结识别器共用同一恢复输出。原识别器 E104 与旧实增益接近，迁移到 E112 或 E108 均退化。正式主对照为 E112。原版相对收到波形有非零编辑的次数共 179986 / 180000，Clean 为 342 / 30000。

| 识别器 | 波形输入 | Clean (%) | 六景准确率 (%) | 六景 Macro-F1 (%) | 相对直通 (pp) | 纠错 | 翻错 | 改善接收机数 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 无增强 E108 | 研发版 PAWR-Net V18 | 94.8400 | 52.7456 | 50.8544 | -9.3828 | 17619 | 34508 | 0 |
| 星地增强 E112 | 研发版 PAWR-Net V18 | 94.6067 | 56.3578 | 53.0167 | -15.2039 | 14678 | 42045 | 0 |
| 历史增强 E104 | 研发版 PAWR-Net V18 | 95.2233 | 82.5256 | 82.5356 | 8.2406 | 20888 | 6055 | 15 |
| 无增强 E108 | 直通 | 94.8467 | 62.1283 | 61.7318 | 0.0000 | 0 | 0 | 0 |
| 星地增强 E112 | 直通 | 94.6233 | 71.5617 | 71.5165 | 0.0000 | 0 | 0 | 0 |
| 历史增强 E104 | 直通 | 95.2200 | 74.2850 | 74.3329 | 0.0000 | 0 | 0 | 0 |

分场景结果见 [配对数据](comparison.csv) 和 [完整结果](scores.json)。六景等权，不含 Clean。按接收机分层，将同一物理包的六景合为一个配对单元，用样本方差计算均值差的正态近似 95% 区间，仅描述固定接收机和固定模型下的样本变动。
