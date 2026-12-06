# WiSig paired-packet rank fixed-weight receiver replication

## 固定权重复测预登记

沿用通过首筛的 s4593 原权重与推理规则，在登记 RX14-7 排除先前五个目标筛查面板共 1800 个物理 ID 后，以 seed 2026114627 抽取 600 包；历史完整基准和该接收机已曝光。selector 从混合真值索引只读取接收机字段，所有五行两景预测固定后独立 CPU 读取 TX 真值评分。以 seed 2026114628 固定两半，相对直通、R17、DURA v1、WiSig 实增益，低城区每半净增至少 2 包，clean 净变化至少 −4 包；同时报告配对区间及 TX/day 退化，关注首筛标签索引 1 的净 −5/101。候选此前唯一独立 P0/P1 审查已完成，启动首步为真实 checkpoint no-query smoke。执行命令、输出、资源和技术停止规则见 experiment.json，commit `857ae6492b2dc3a262c5ea10c4a553b86daf7387`。

## 固定权重复测结果

低城区候选 406/600、DURA 402/600：改对 26、改错 22、净 +4（+0.67 个百分点），固定两半 +6/−2，配对 bootstrap 95% 区间 −9 至 +16 包，未达到预登记门槛；clean 候选 472、DURA 471，净 +1。标签索引 1 净 −5/99，与首筛该组净 −5/101 方向一致；标签索引 0 净 −2/88，索引 5 净 +9/110。按日期 3 月 1 日净 −1/152、3 月 8 日净 +6/147、3 月 15 日净 −2/151、3 月 23 日净 +1/150。结果保留，未启动该候选完整矩阵；历史完整基准和该接收机已有曝光。预测、评分和分组在 `project:/local_artifacts/20261128-phase1-wisig-pair-rank-replicate-s2026114625-r01/readback/`。

- run_id：`20261128-phase1-wisig-pair-rank-replicate-s2026114625-r01`
- group_id：`phase1-wisig-multiscene-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Unchanged s4593 source-frozen weights evaluated on RX14-7, 600 packets excluding five earlier panels totaling 1800 IDs.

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
