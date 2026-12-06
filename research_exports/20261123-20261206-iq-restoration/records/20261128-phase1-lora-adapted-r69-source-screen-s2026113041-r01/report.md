# LoRa 适配 R69 的源域同包对照表征

- run_id：`20261128-phase1-lora-adapted-r69-source-screen-s2026113041-r01`
- group_id：`phase1-lora-adapted-r69-matched-source`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

冻结此前未晋级的五源 RX group 候选，仅在新 rtl_1 源 V 300 包上表征同契约 LoRa 独立训练 R69 历史门控半幅对照。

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

## Source matched control result

300 fresh rtl_1 source V packets. Low urban correct: direct 141, LoRa native R17 81, real gain 189, LoRa-adapted R69 historical gate/half-dose 147, fixed group fusion 188. Group vs adapted R69 repaired 61, harmed 20, net +41, halves +23/+18, 95% paired interval [+25,+58]; vs real gain repaired 4, harmed 5, net -1, halves -1/0, 95% interval [-7,+5]. Clean direct 286, R17 284, real gain 287, adapted R69 286, group 286. Control characterization only: group had failed earlier and remains non-promoted. Source V and target benchmark historically exposed.

No new training. LoRa R69 independent source-only LU lineage 39520 updates and historical source-fitted gate/half-dose; this is a data-contract adaptation, distinct from WiSig fixed DURA v1 weights/runtime. Original weights and outputs preserved. Full target seven-view testing and overall objective remain pending.
