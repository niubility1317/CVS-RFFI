# WiSig residual packet-contrast target screen

- run_id：`20261128-phase1-wisig-residual-contrast-target-s2026113265-r01`
- group_id：`phase1-wisig-residual-contrast-target-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Frozen source-only residual/clean packet contrast fusion on a new disjoint target panel.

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

## 目标小规模筛查

历史曝光目标 RX 1-1，300 包与以往各轮互斥；两景全部预测固定后独立 CPU 评分。候选低城区 201/300，R17 204，DURA 195；对 R17 改对 2、改错 5、净 −3，两半 −2/−1，区间 −9 至 +2；对 DURA 改对 28、改错 22、净 +6，两半 +6/0，区间 −7 至 +19。clean 相对 DURA 净 −1。未通过预登记所有对照及半样本门槛，不进入全矩阵。逐 TX/日期见本地 groups.json，完整同包配对及区间见 score.json。

历史目标 benchmark 和先前筛查已曝光，新面板须与先前面板一起从保留子集排除。预选样本由独立 CPU 从混合真值索引仅提取 receiver，预测进程不读 TX；全部预测固定后独立评分连接 TX。原目标 residual/post-sync/no-EQ，源训练载频 2462 MHz、目标 2450 MHz。
