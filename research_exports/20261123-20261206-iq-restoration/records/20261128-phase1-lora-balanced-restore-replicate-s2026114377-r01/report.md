# LoRa balanced restoration independent receiver replication

- run_id：`20261128-phase1-lora-balanced-restore-replicate-s2026114377-r01`
- group_id：`phase1-lora-balanced-restoration-replication`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed s4337 on goal-unused rtl_4, 600 registered packets, low urban and clean.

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

## 预登记复测

固定源训练 s4337 权重，在本目标未筛查的 rtl_4 注册接收机从2000包按seed 2026114377无放回固定600包；历史完整目标基准已曝光。低城区和clean共两景、六行：直通、原生R17、实增益、LoRa源训练R69适配、探索父版及融合候选。相对四项主要对照，低城区两个预固定300包半区各净增至少4包且clean净变化至少−4包；逐TX、配对95%区间另报告。所有预测冻结后独立CPU连接真值。N607单卡首选GPU5，发布命令、commit、CWD、权重和不可覆盖输出路径见experiment.json；技术失败停止并保留产物。独立P0/P1审查及真实源U两包六行no-query smoke通过。

## 独立接收机复测结果

N607 GPU5 完成 rtl_4 600包两景全部六行预测，冻结后独立CPU评分。低城区候选380/600，实增益376/600，改对19、改错15、净+4，两个半区0/+4，95%配对区间−7至+15；clean候选549/600、实增益550/600。未满足两半各至少+4包的预登记规则。低城区TX1净−5/64，TX2净−1/61；clean TX4净−3/62。全部预测、评分及逐TX结果保存在 local_artifacts 本run的readback。历史全量基准已曝光，此接收机和600包本目标首次筛查，加入曝光记录。
