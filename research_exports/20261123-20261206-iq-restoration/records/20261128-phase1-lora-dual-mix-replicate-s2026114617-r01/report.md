# LoRa fixed original-restorer mix independent receiver replication

## 固定权重复测预登记

沿用首筛通过的 s4569 原权重、W24 E104 默认头及原推理规则，在登记接收机 rtl_6 的 2000 个物理索引中以 seed 2026114617 不放回抽取 600 包；本目标先前未找到该接收机的筛查记录，历史完整基准已覆盖该接收机。clean 和 practical_low_urban 共六行预测全部冻结后独立 CPU 真值评分。以 seed 2026114620 固定两半，相对直通、原生 R17、实增益和 LoRa 适配 R69，每半低城区同包净增至少 2 包，clean 净变化至少 −4 包。报告配对区间和逐 TX 退化。候选结构和权重不变；唯一独立 P0/P1 审查已用于 s4569，复测启动首步真实 checkpoint no-query smoke。路径、命令、资源和停止规则见 experiment.json，commit `2682ef0db26c4b68de561fed512f68abe9c2a5ab`。

## 复测结果

冻结后独立评分：低城区候选 366/600、实增益 367/600，改对 3、改错 4、净 −1，两半 −1/0，配对 bootstrap 95% 区间 −7 至 +4 包，未通过；clean 均 584/600。低城区标签索引 2、6、7 分别净 −1，其余组净变化为 0 或 +1。首筛净 +5 未复现，保留权重与负结果，不启动该候选全矩阵。逐包结果与分组位于 `project:/local_artifacts/20261128-phase1-lora-dual-mix-replicate-s2026114617-r01/readback/`。

- run_id：`20261128-phase1-lora-dual-mix-replicate-s2026114617-r01`
- group_id：`phase1-lora-hard-margin-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed s4569 source-trained native R17/realgain mix on 600 sampled rtl_6 packets.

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
