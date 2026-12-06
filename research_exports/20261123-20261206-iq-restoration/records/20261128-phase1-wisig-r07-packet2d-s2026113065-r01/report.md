# WiSig R07 与包级二维实增益

- run_id：`20261128-phase1-wisig-r07-packet2d-s2026113065-r01`
- group_id：`phase1-wisig-r07-packet-context-gain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

从合法源域 F-free R07 父估计器初始化，全新二维实增益头，使用源 U 同潜变量 Full 至 Residual 配对。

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

VERIFIED archive transfer and remote compile; dispatcher PID 4046989, fit PID 4047004, GPU 7; real source U checkpoint smoke and independent review passed, fit step 1 logged.

## Source screen result

300 fresh RX3 source V packets, 100/day. Low urban correct: direct 173, R17 230, fixed DURA v1 223, real gain 152, 2D fusion 156. Fusion vs R17 repaired 12, harmed 86, net -74, halves -38/-36, 95% interval [-92,-56]; vs DURA repaired 19, harmed 86, net -67, interval [-85,-48]. Clean fusion/R17 280/300, DURA 279/300. Failed preregistered promotion; no formal target test. Parent/source V and historic target results exposed.

Training: 1500 updates x16 U, 24000 source U exposures, 891.29 seconds, peak CUDA 612546048 bytes; 139395 new gain parameters; plus parent 1500 x16 U and inherited costs. No F/TX training reads. Source U diagnostic from the paired-residual experiment found Full and Residual nearly identical, consistent with an identity-seeking target hypothesis.
