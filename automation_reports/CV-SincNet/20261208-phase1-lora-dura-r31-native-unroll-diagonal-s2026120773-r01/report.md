# LoRa DURA 原生整包双阶段展开（逐 chirp 独立频带求解）

- run_id：`20261208-phase1-lora-dura-r31-native-unroll-diagonal-s2026120773-r01`
- group_id：`phase1-lora-dura-observation-residual`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

在冻结 R104 底座上更换整个恢复增量网络，训练复数观测去噪、跨 chirp 信号先验与双阶段数据一致性。两臂只改变每个频带的算子是否耦合 chirp。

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

## 预检终止与接续

N607 调度器在训练前报告候选卡空闲显存不足，远端状态为 FAILED。本次没有训练权重或预测产物。随后按相同科学配置建立独立输出目录，增加 GPU 2 备选。 [接续运行](../20261208-phase1-lora-dura-r31-native-unroll-diagonal-s2026120773-r02/report.md)
