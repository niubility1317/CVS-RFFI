# LoRa real-gain phase-preserving correction source training

## 本轮预登记

采用与 WiSig 同一正实频率增益核心，LoRa 以来源合法的原生 8192 点实增益输出为相位锚点，固定原生 R17 提供逐包物理特征；新模块从单位增益开始，范围 [0.75, 1.25]。使用源 L 2800 包真实标签和源 U 5000 包，经授权的冻结 W24 E104 产生 U 伪标签（阈值 0.95），不访问 U 真值或目标数据；源 L/U 各 5 包每步，六景受扰、固定 3000 步。损失包含识别、源实增益基线正确包保护、clean 保护和波形/平滑约束。数据选择复用合法源 seed 2026114509，不继承目标筛查候选权重。训练耗时不含继承识别器和恢复器成本。具体环境、命令、路径、停止规则与权重来源见 experiment.json；commit `14470c74442759b4455f4c5fb9c6b891cb79ff95`。真实 source batch10 与独立 P0/P1 审查通过。

- run_id：`20261128-phase1-lora-phase-rank-s2026114649-r01`
- group_id：`phase1-lora-hard-margin-physical`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Frozen E104 supervised source-L/U training of positive real gain preserving LoRa native real-gain output phase.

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
