# WiSig R07 与实增益源域续训

- run_id：`20261128-phase1-wisig-r07-action-continue-s2026112945-r01`
- group_id：`phase1-wisig-r07-action-continue`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

从源域筛查过的 R07 和增益父权重继续训练，保留源域 F-free 权限，冻结 R02 与 R17 先验。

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

VERIFIED: archive transfer and remote compile passed; dispatcher PID 3856993; fit PID 3857060; GPU 7; log grew beyond fit step 300. Independent P0/P1 review and real-parent no-query smoke passed. Parent was selected from exposed source screens; formal target evaluation remains pending.

## Source screen result

300 fresh source V RX8 packets, 100 per day. Low urban correct: direct 199, R17 270, independent real gain 176, source-screened parent 269, continued candidate 270; candidate versus R17 repaired 1, harmed 1, net 0, halves 0/0, paired bootstrap 95% interval [-3,+3] packets. Clean: candidate 296/300, R17 296/300, parent 296/300. Failed preregistered promotion; no formal target test. Source V and historical target benchmarks had prior exposure; parent selected using exposed source screens.

Additional training: 1500 updates, 24000 source U exposures, 949.07 seconds, 452204032 bytes peak CUDA allocation; plus inherited 1500 updates. No TX or classifier training access. DURA v1 matching screen/formal comparison remains outstanding. Independent score and fit copied to local artifact readback.
