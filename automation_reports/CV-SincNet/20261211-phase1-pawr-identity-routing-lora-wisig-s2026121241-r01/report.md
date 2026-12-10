# PAWR-Net 同域识别保真与共同候选验证

- run_id：`20261211-phase1-pawr-identity-routing-lora-wisig-s2026121241-r01`
- group_id：`pawr-packet-branch-selection`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

同域固定识别器只离线标注合法源U clean及匹配practical。两个排序择支、三种中间权重和联合判据。两个各自单数据集的冻结权重分别验证两域旧1200及新300。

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

## 运行与评分更正

两侧选择头训练完成。四组各三个源面板的预测均已冻结。首次评分误将实增益占比 25% 的候选列作为 LoRa 新面板的正式原生实增益对照。该对照从已保存的原生实增益端点恢复，原文件与本轮训练及所有逐包预测保留。使用 [r02 的修正结果](../20261211-phase1-pawr-identity-routing-lora-wisig-s2026121241-r02/report.md)。
