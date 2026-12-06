# LoRa expanded-source packet gate cross-receiver replication

- run_id：`20261128-phase1-lora-expanded-gate-replicate-s2026113697-r01`
- group_id：`phase1-lora-hard-margin-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed source-trained expanded gate s3665 on 300 b200_mini_2 physical packets disjoint from both prior goal panels.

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

## 跨 RX 固定权重复测

历史完整测试曝光；b200_mini_2 新 300 包先排除 s3393 和 s3633 共 600 包。独立 truth-last：低城区扩源路由 171/300，实增益 170/300，改对 2、改错 1、净 +1，两半 0/+1，95% 配对区间 −2 至 +5；clean 两者 298/300，直通 300/300。与小源门控及 s3337 父版预测同准确数；TX 4 组改对 1、改错 1，TX 7 组改对 1。未通过固定门槛，不进完整矩阵；新 300 包记入曝光。
