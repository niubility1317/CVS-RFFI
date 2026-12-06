# WiSig 同潜变量 Full 至 Residual 的 R07 实增益训练

- run_id：`20261128-phase1-wisig-r07-paired-residual-s2026113049-r01`
- group_id：`phase1-wisig-r07-paired-residual-gain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

从合法源域 F-free R07 实增益父版权重续训，使用同源同潜变量的 Full 输入和 Residual 目标，训练与推理的观测尺度一致。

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

VERIFIED archive transfer and remote compile; dispatcher PID 4031568, fit PID 4031647, GPU 7, source training step 150 logged, process memory 800 MiB. Independent P0/P1 review and real-checkpoint no-query smoke passed, including original DURA Graph-RR batch 48 and 12.

## Source screen result

300 fresh RX1 source V packets, 100/day. Low urban correct: direct 177, R17 270, fixed DURA v1 265, real gain 160, R07 parent 269, candidate 170. Candidate vs R17 repaired 6, harmed 106, net -100, halves -56/-44, 95% paired interval [-116,-83] packets; vs DURA v1 repaired 5, harmed 100, net -95, 95% interval [-112,-78]. Clean all methods 299/300. Failed preregistered promotion, no formal target test. Parent selected using exposed source V; historic target benchmark exposed.

Training: 1500 updates x16 U, 24000 source U exposures, 898.54 seconds, peak CUDA allocation 452236800 bytes; plus source parent 1500 updates x16 and inherited original R17/realgain cost. No F/TX training access. The same-latent Full-to-Residual target did not preserve recognition in this screen.

## Source U diagnostic

First 256 legal U low-urban cached pairs, no target reads: Full vs Residual complex coherence median 0.9999999877 and relative MSE median 3.22e-8 (p90 2.06e-6); both have approximately unit RMS. This supports the hypothesis that Full-to-Residual loss encourages an output close to the disturbed input in this cached sample. The diagnostic does not establish the sole cause of recognition degradation. Source diagnostic artifacts are in local readback.
