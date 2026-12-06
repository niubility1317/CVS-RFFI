# LoRa ordered pipeline timing, spawn-root recovery

- run_id：`20261130-phase1-fusion-pipeline-speed-s2026115401-r02`
- group_id：`phase1-training-testing-throughput`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

LoRa-only retry of the pre-registered exact-same-IQ timing. Add the immutable current release to spawn worker import path. Keep GPU 7, four CPU workers, the same fixed 259 lawful source packets, model checkpoint, comparisons and eight alternating measurements.

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

尚无结果。按预登记artifact逐项记录路径和缺项；保留每row与RX/day/TX/scene/K/seed的对应关系。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## LoRa 实测

在 N607 GPU 7 上使用同一冻结 LoRa 频率加权恢复器和 W24 默认头。四个 CPU 进程生成合法源包的原生 Full 低城区视图。8 次交替计时纳入信道生成、恢复及分类。GPU 批量均为 16，连同末尾 3 包逐值比较。

| 259 包 | 原路径 | 流水线 | 加速倍数 |
|---|---:|---:|---:|
| 中位耗时 | 10.141 秒 | 7.418 秒 | 1.37 |
| P95 | 10.701 秒 | 7.705 秒 | 1.39 |

259 包的信道 IQ 和冻结候选分类均逐值一致。两侧峰值 GPU 已分配内存均为 298.252 MiB。首个 run 的 LoRa 子进程导入失败已在同矩阵重试中修复。WiSig 沿用 r01 的已完成测量。当前结果计入 LoRa 信道生成，正式七景矩阵耗时尚未实测。

[逐项耗时和显存](project:/local_artifacts/20261130-phase1-fusion-pipeline-speed-s2026115401-r02/readback/lora.json) · [WiSig 实测](project:/local_artifacts/20261130-phase1-fusion-pipeline-speed-s2026115401-r01/readback/wisig.json)
