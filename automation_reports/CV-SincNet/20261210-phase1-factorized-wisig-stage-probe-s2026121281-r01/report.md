# WiSig 同包时延、相位和固定门控 CG 拆解

- run_id：`20261210-phase1-factorized-wisig-stage-probe-s2026121281-r01`
- group_id：`evidence-conditioned-recovery`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

使用已冻结源V同一批IQ，固定网络门控的粗恢复、第一阶段和完整输出，另测DURA原时频粗恢复、DURA第一阶段、固定时延补偿、离线真相位/尾段反事实。含clean操作只用于离线判别不可部署。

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

## 技术故障与接力

旧归档的冻结模型加载器只接收三个参数。首个预测前出现签名错误。r02 保留相同源域数据、门控与读出矩阵，已完成独立诊断。
