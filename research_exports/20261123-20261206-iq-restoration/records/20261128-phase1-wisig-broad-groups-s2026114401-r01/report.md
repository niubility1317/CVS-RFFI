# WiSig broad-source physical-group DURA fusion

- run_id：`20261128-phase1-wisig-broad-groups-s2026114401-r01`
- group_id：`phase1-wisig-paired-residual-consistency`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Use 5000 allowed source U packets and two generated matched-carrier views for 3000-step TX-free F-free training.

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

WiSig原DURA及R17合法权重、新随机gain；仅取5个源RX各1000条合法U，共5000，生成2450 MHz两种低城区观测，按源RX标准化包级物理特征形成8组，训练R07、DURA先验与gain，R02固定，3000步固定最后一步。F、TX标签、V、target训练读取均0；不把物理组视作TX标签。N607首卡显存至少8 GiB，命令、commit、CWD、路径和故障停止规则见experiment.json。独立P0/P1审查与真实源双视图批次梯度通过。正式目标筛查s4409预登记。
