# WiSig R07 实增益与源域同包对比训练

- run_id：`20261128-phase1-wisig-r07-packet-contrast-s2026112969-r01`
- group_id：`phase1-wisig-r07-packet-contrast-gain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

从同契约原始 R17 出发，源 U Full 低城区配对训练 R07 与实增益，增加恢复输出和同包 clean IQ 的对比损失。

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

VERIFIED archive transfer and remote compile; dispatcher PID 3921654, fit PID 3921666, GPU 7, source-only fit step 1 logged; real-checkpoint no-query smoke and independent P0/P1 review passed. Formal target and DURA v1 control pending.

## Source screen result

300 fresh source V RX3 packets, 100/day. Low urban correct: direct 174, R17 243, independent real gain 156, R07 action parent 244, contrast candidate 240. Candidate vs R17 repaired 2, harmed 5, net -3, halves -3/0, paired bootstrap 95% interval [-8,+2] packets; vs R07 parent net -4. Clean candidate and R17 both 289/300. Failed preregistered promotion; no formal target test. Source V and historic target benchmarks previously exposed.

Training: 1500 updates, 24000 source U exposures, 817.61 seconds, peak CUDA allocation 429837312 bytes; R07/gain train, R02/R17 priors frozen. No TX/F access. DURA v1 matching screen/formal comparison remains outstanding. Independent score and fit in local readback.
