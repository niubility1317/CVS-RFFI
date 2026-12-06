# WiSig domain-robust fixed-weight receiver replication

- run_id：`20261128-phase1-wisig-domain-robust-replicate-s2026114585-r01`
- group_id：`phase1-wisig-multiscene-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Unchanged s4553 source-frozen weights evaluated on RX14-7, 600 new-to-goal packets excluding four earlier panels.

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

## 独立接收机复测预登记

固定首筛通过的s4553原权重，选择登记RX14-7并排除该RX此前四个互不重叠各300包的目标面板共1200 ID，从剩余登记物理ID以seed2026114587抽600包；历史完整测试及该RX已曝光。独立CPU selector只从混合truth索引访问receiver字段，TX标签在全部两景五行预测冻结后才由独立CPU scorer连接。对直通、原R17、固定DURA与实增益，各固定半区低城区净增≥2且clean净变化≥−4；报告同包改对/改错、区间及逐TX/日期退化，首筛3月8日及TX1/TX2负变化须如实呈现。只有复测成功且分组退化得到解释，才可按目标要求固定完整矩阵；命令、commit、CWD、路径、停止规则见experiment.json。原候选唯一独立P0/P1审查已完成，复测启动首步真实权重no-query smoke。

## 固定权重复测结果

独立 truth-last 评分已完成，未通过晋级规则。RX14-7 低城区候选 369/600、固定 DURA 408/600：同包改对 24、改错 63、净变化 −39（−6.5 个百分点），两个固定半区分别 −27、−12；配对 bootstrap 95% 区间为 −57 至 −21 包。clean 候选 464/600、DURA 466/600，净变化 −2。与 R17 比低城区净增 22，但未满足相对 DURA 的门槛。

相对 DURA，低城区 TX1 净 −22/93、TX3 净 −16/105；3 月 1 日净 −10/150、3 月 8 日净 −5/166、3 月 15 日净 −20/155、3 月 23 日净 −4/129。首筛 RX1-1 的低城区净增 11/600 未在固定权重的新接收机上复现。此结论只针对所测面板和固定权重；登记接收机及历史完整基准已曝光，此面板 600 个物理包排除了本目标此前在该接收机使用的 1200 包。

结果、预测和分组位于 `project:/local_artifacts/20261128-phase1-wisig-domain-robust-replicate-s2026114585-r01/readback/`。不扩展该版本的全矩阵，保留其权重与负结果。
