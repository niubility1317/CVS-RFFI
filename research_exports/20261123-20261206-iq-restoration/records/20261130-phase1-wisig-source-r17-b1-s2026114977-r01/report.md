# WiSig 源预选 R17 教师融合 b1

- run_id：`20261130-phase1-wisig-source-r17-b1-s2026114977-r01`
- group_id：`phase1-staged-scratch-dura-real-gain-latency`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前状态：已发布；训练或预登记测试调度正在运行。

## 目的与对照

Fresh source-only 18000-step WiSig fusion with source-preselected R17 waveform teacher and fixed seven-view test.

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

## 训练与正式测试来源

[源预选 R17 教师替代版预登记](../20261130-phase1-wisig-source-r17-mv-r01/preregistration.md)。前一 DURA 教师候选来源资格未核实，原产物保留；本版从随机初始化训练，候选训练和预测不加载 DURA v1 checkpoint。历史 DURA 仅作为用户指定的已曝光比较对照与独立测速对照。
