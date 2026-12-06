# LoRa source-guided original-restorer frequency mix

- run_id：`20261128-phase1-lora-dual-mix-s2026114569-r01`
- group_id：`phase1-lora-hard-margin-physical`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Freeze legally sourced native R17 and real gain, train a new real frequency mixture with source E104 guidance, source baseline-correct and clean preservation.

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

## 最小预登记

固定原LoRa源训练R17与原生实增益、新建逐频sigmoid实权重混合，初始偏实增益约0.982；冻结E104授权源L真标签与U置信度≥0.95伪标签指导，另约束源实增益已判对样本及clean保持。合法源L2800/U5000和六景样本选择/模拟命名空间与s4505相同，仅复用源数据规则，未继承s4505或目标筛选权重；固定3000步，不读U真值、V、目标。GPU空闲至少8 GiB启动，真实batch10峰值约497 MiB；命令、commit、环境、CWD、路径和技术停止规则见experiment.json。独立P0/P1审查与源L/U真实批次通过；目标600包筛查s4577预登记。
