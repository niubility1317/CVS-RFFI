# LoRa and WiSig training and prediction acceleration

- run_id：`20261130-phase1-cue-training-prediction-speed-s2026115337-r02`
- group_id：`phase1-training-testing-throughput`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：ANALYZED（双路径真实源测速完成）

## 目的与对照

Synchronized wall time at the two real frozen cue weights. Eight alternating old/new runs on each RTX 3090. Forward-and-backward pairs are fixed source IQ; no optimizer update. End-to-end recovery plus the original default head uses 256 source U IQ records per dataset, with the same predefined generic noise on alternate rows. Do not access target. Prediction includes both candidate and anchor decisions, relative correction dose, and NumPy-to-device copy. Observation generation is outside the timing.

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

已完成新旧速度及结果对照。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## 实测结果

同卡交替测 8 次，表中为中位耗时。预测计入从 NumPy IQ 到 GPU、恢复、候选和锚点识别与剂量输出。计时从已有 IQ 开始。

| 数据集 | 操作 | 原路径 | 加速路径 | 加速倍数 |
|---|---|---:|---:|---:|
| lora | 训练前向及反传 | 459.22 ms | 451.24 ms | 1.02 倍 |
| lora | 256 包预测 | 7541.12 ms | 3212.51 ms | 2.35 倍 |
| wisig | 训练前向及反传 | 760.79 ms | 389.37 ms | 1.95 倍 |
| wisig | 256 包预测 | 1016.85 ms | 505.24 ms | 2.01 倍 |

两侧各 256 包的候选标签与锚点标签逐值一致。训练梯度差、剂量差、P95 与峰值显存见测速文件。

[LoRa 测速](project:/local_artifacts/20261130-phase1-cue-training-prediction-speed-s2026115337-r02/readback/lora.json) · [WiSig 测速](project:/local_artifacts/20261130-phase1-cue-training-prediction-speed-s2026115337-r02/readback/wisig.json)
