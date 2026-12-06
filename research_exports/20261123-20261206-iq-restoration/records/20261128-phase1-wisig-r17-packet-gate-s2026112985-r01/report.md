# WiSig R17 与 R07 实增益逐包门控

- run_id：`20261128-phase1-wisig-r17-packet-gate-s2026112985-r01`
- group_id：`phase1-wisig-r17-packet-gate`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

冻结原始 R17 和源筛查过的 R07 实增益候选，训练仅使用当前包可获得信息的逐包门控。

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

VERIFIED archive transfer and remote compile; dispatcher PID 3947087, fit PID 3947156, GPU 7, source-only fit step 1 logged; real-checkpoint no-query smoke and independent P0/P1 review passed. Formal target and DURA v1 control pending.

## Source screen result

300 fresh source V RX4 packets, 100/day. Low urban correct: direct 182, R17 261, real gain 153, prior fusion 264, frozen R07 parent 263, gate 263. Gate vs R17 repaired 2, harmed 0, net +2, halves 0/+2, paired bootstrap 95% interval [0,+5] packets; gate and parent predictions identical. Clean candidate and R17 both 294/300. Failed preregistered promotion; no formal target test. Parent selected using exposed source V; historic target benchmark previously exposed.

Gate training: 1500 updates, 24000 source U exposures, 490.30 seconds, peak CUDA allocation 81590272 bytes; 11041 new parameters, plus parent 1500 updates/24000 U exposures and inherited original R17/realgain costs. No TX/F access. DURA v1 matching screen/formal comparison remains outstanding. Independent score and fit in local readback.
