# LoRa 五接收机均衡的 R07 实增益稳健训练

- run_id：`20261128-phase1-lora-r07-group-robust-s2026113017-r01`
- group_id：`phase1-lora-r07-group-robust-gain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

从同契约源域 E104 指导的 R07 实增益父版继续训练，按五个源接收机均衡取样并增加平滑最难组识别损失。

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

## Launch evidence

VERIFIED archive transfer and remote compile; dispatcher PID 3987563, fit PID 3987904, GPU 5, source generation and training step 100 logged, process memory 7714 MiB. Independent P0/P1 review and real-checkpoint 5 L + 5 U no-query smoke passed; parent source screens exposed and previously failed receiver replication.

## Source screen result

300 fresh rtl_1 source V packets. Low urban direct 142, R17 89, real gain 181, fusion 182; vs real gain repaired 4, harmed 3, net +1, halves 0/+1, 95% paired interval [-4,+7] packets. Clean fusion and real gain both 285/300. Failed preregistered promotion. Train 1500 updates x5 L and 5 U, 6916 accepted pseudo labels, 1111.49 seconds, peak CUDA 7607258624 bytes; plus parent 1500 updates. Frozen E104 guided, U TX hidden; parent and source V historically exposed. Formal seven-view acceptance remains pending.
