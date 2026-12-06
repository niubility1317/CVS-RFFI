# wisig 源初始化恒等实增益融合训练

- run_id：`20261130-phase1-wisig-inherited-fusion-s2026115065-r01`
- group_id：`phase1-source-initialized-real-gain-fusion`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Source-initialized restoration plus identity-initialized real gain; two fixed 4000-step phases.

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

## 2026-11-30 启动状态

已通过真实源权重无目标冒烟，GPU 3 训练 PID 3583871。 发布归档传输校验和远端编译通过；训练和筛查结果尚待完成。

[训练与筛查预登记](../20261130-phase1-inherited-fusion-r01/preregistration.md)。历史完整目标和既有研发面板已曝光。
