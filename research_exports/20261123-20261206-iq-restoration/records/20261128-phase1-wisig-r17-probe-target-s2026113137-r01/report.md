# WiSig frozen R17 and probe equal mixture target screen

- run_id：`20261128-phase1-wisig-r17-probe-target-s2026113137-r01`
- group_id：`phase1-wisig-r17-probe-target-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

One historically exposed target receiver, frozen R17 and source-only probe real gain with matched controls and independent truth-last scoring.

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

## 目标小规模筛查结果

历史已曝光目标 RX 1-1 的 300 包；原正式 residual/post-sync/no-EQ 观测，预测九行、clean 和低城区全部固定后独立 CPU 评分。候选低城区 214/300，R17 210/300，固定 DURA v1 218/300，实增益 154/300；clean 分别 249、249、248、247。相对 R17 改对 4、改错 0，净 +4，两半 +2/+2，95% 配对区间 +1 至 +8；相对 DURA v1 改对 17、改错 21，净 −4，两半 +1/−5，区间 −16 至 +8。相对原探针净 +2，两半 +1/+1。未通过预登记全部对照的门槛，不启动本版权重的全矩阵。

独立 CPU 样本选择进程读取混合真值索引，仅提取 receiver 字段，固定 ID；该文件也包含 TX 标签。预测进程未连接真值；全部预测冻结后独立评分才使用标签。源训练模拟载频 2462 MHz，正式目标参考 2450 MHz；预处理及 residual 处理路线一致。历史目标已曝光，后续保留部分须排除本次物理 ID。逐 TX/日期结果见本地 groups.json。
