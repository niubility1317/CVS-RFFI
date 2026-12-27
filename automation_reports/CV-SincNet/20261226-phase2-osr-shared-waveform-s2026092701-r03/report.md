# 周期相干度与频谱形状的双波形拒识

- run_id：`20261226-phase2-osr-shared-waveform-s2026092701-r03`
- group_id：`phase2-osr-shared-waveform`；类别：`diagnostic`；阶段：`Phase2-OSR-source-development`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

用同一准入规则比较周期相位、形状以及二者联合。两台接收机同机和交换，使用首轮的物理划分。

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

## 已取消，未发布

用户于 2026-12-27 指定后续仅在 WiSig 研发。本次双波形登记停止。已独立核对 N607 不存在本编号的 run、release 与发布包，OSR 队列为空。代码保留，未在真实记录上启动本次试验。后续 WiSig 采用新的独立编号，原登记不转用。
