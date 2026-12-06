# 统一恢复两臂独立直接配对评分

- run_id：`20261130-phase1-unified-phase-pair-score-s2026113057-r01`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

仅在末端融合及阶段反馈均完成两数据集七景冻结预测后，对同物理包评分。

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

## 启动证据

已核实两端 CPU 评分接力在线，等待两臂的 LoRa 与 WiSig 七景预测全部冻结。核实时真值尚未读取。 N607 归档传输 VERIFIED，远端 compile PASS。

代码提交 `ee42aa9ca40a183e7783b8f78e98d61cc0042c2b`。运行证据见本机对应 run 的 `launch-readback.json`。

该运行只做两臂直接配对。各臂相对较强对照的独立评分继续走各自原有队列。
