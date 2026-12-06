# LoRa clean-aware class-balanced listwise routing

- run_id：`20261128-phase1-lora-class-balanced-s2026114121-r01`
- group_id：`phase1-lora-hard-margin-physical`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Train clean/low-urban listwise direct/realgain/s3337 route with legal source L and U pseudo-class-balanced minibatches.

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

## 预登记

在直通、实增益和 s3337 的 clean/低城区双视图 listwise 路由上，按合法源 L 真标签和 U clean E104 置信度至少 0.95 的伪标签，对全部十类均衡抽样；batch128 每类 12 条、另外随机八类各 1 条，固定 1500 更新。源 L100/U4500，排除父模型直接源训练 ID；不读取 U 真值、V 或目标。少于 128 个有效视图、任一十类缺失、非法输入或非有限值即停止。小批独立审查有一类缺失，仅用临时填补空组验证采样与有限非零梯度；正式代码保留全部十类非空条件。之前 TX7 clean 退化促成该通用均衡假设，不参与源训练或选模。N607 命令、路径、资源、commit a26f17865 见 experiment.json。
