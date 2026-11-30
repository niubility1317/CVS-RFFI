# 统一相位保持恢复 terminal score

- run_id：`20261130-phase1-unified-phase-terminal-score-s2026113057-r01`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

严格同构的两阶段恢复，比较反馈-末端融合。每侧独立权重，种子和预算匹配。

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

## 启动读回 2026-11-30T11:27:58.290+08:00

N607 已独立核对运行归属、PID/CWD/命令行，状态 WAIT_ALL_FORMAL_PREDICTIONS。尚无已冻结预测或准确率。 本机 LoRa 独立等待器 PID 28356，两侧预测齐备前保持真值关闭。

N607 controller PID 3476058。归档比对 VERIFIED，远端 compile PASS。 实际挂起状态见[启动读回](E:/type10-7/local_artifacts/unified-restoration-s2026113057/launch-readback.json)。
