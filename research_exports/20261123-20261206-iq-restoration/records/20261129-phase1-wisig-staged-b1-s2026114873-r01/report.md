# wisig 三阶段融合批量1推理测速

- run_id：`20261129-phase1-wisig-staged-b1-s2026114873-r01`
- group_id：`phase1-staged-scratch-dura-real-gain-latency`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Source-only B1 timing and unique parameter counts after formal prediction completes.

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

## 登记字段更正

启动后核对发现 experiment.json 的 data 2026114781 沿用了先前 scratch 版字段。当前三阶段 WiSig 使用 2026114841 初始化和逐步采样，以 2026114845 选择 15 个源 RX／日期域的样本；测试沿用现成冻结参考观测。更正只涉及文字登记，不改变模型、数据或运行命令。
