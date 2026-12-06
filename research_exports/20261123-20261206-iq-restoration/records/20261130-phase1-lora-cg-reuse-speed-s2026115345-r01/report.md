# LoRa R17 CG reuse end-to-end speed check

- run_id：`20261130-phase1-lora-cg-reuse-speed-s2026115345-r01`
- group_id：`phase1-cg-reuse-throughput`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：ANALYZED（LoRa CG 复用真实源测速完成）

## 目的与对照

Compare the original LoRa cue training and prediction path with the combined acceleration: packed training, the existing exact-arithmetic innovation reuse in each pair of CG updates, tensor W24, and batch 16 prediction. Use the same genuine frozen weights and source-only U rows, no optimizer update and no target access.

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
| lora | 训练前向及反传 | 428.76 ms | 390.27 ms | 1.10 倍 |
| lora | 256 包预测 | 7407.07 ms | 3135.90 ms | 2.36 倍 |

LoRa 的 256 包候选标签与锚点标签逐值一致。训练梯度差、剂量差、P95 与峰值显存见测速文件。

[LoRa 测速](project:/local_artifacts/20261130-phase1-lora-cg-reuse-speed-s2026115345-r01/readback/lora.json)
