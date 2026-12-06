# WiSig source paired-packet ranking 600-packet screen

## 目标筛查预登记

固定 s4593 最后一步权重，使用 RX1-1 已曝光的两个互不重叠各 300 包面板，seed 2026114601 打乱，clean 和 practical_low_urban 共五行：直通、R17、DURA v1、WiSig 实增益、候选。先冻结两景全部预测，再由独立 CPU scorer 接真值；样本、接收机和历史完整基准均有曝光。固定 seed 2026114604 将 600 包分两半；相对四种主对照，低城区每半同包净增至少 2 包，clean 全部净变化至少 −4 包，才可固定权重进入另一接收机复测。报告全部改对改错、配对区间与 TX/day 分组。执行命令、输出路径及技术停止条件见 experiment.json；实际发布 commit `2682ef0db26c4b68de561fed512f68abe9c2a5ab`，候选与测试代码未改变。

## 首筛独立评分

低城区候选 422/600、DURA 412/600，改对 18、改错 8、净 +10，两半 +2/+8，配对 bootstrap 95% 区间 0 至 +19；clean 488 对 487，净 +1。相对 R17 净 +6，两半 +3/+3；四主对照及 clean 门槛通过。标签索引 1 在 101 包中净 −5，索引 3 净 +7，索引 5 净 +5；3 月 8 日净 −2/157。已曝光开发面板不能证明跨接收机收益，固定原权重进行 s4625 新包复测。预测、评分和分组文件位于 `project:/local_artifacts/20261128-phase1-wisig-pair-rank-target-s2026114601-r01/readback/`。

- run_id：`20261128-phase1-wisig-pair-rank-target-s2026114601-r01`
- group_id：`phase1-wisig-multiscene-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed source s4593 paired-packet rank mix, 600 previously exposed RX1-1 packets.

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
