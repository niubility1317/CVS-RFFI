# WiSig R02 粗恢复与内部实增益联合训练

- run_id：`20261128-phase1-wisig-r02-coarse-joint-s2026112953-r01`
- group_id：`phase1-wisig-r02-coarse-gain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

从原始同契约 R17 出发，仅以源 U Full 低城区配对训练 R02 粗恢复和实增益，冻结 R07 和 R17 先验。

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

VERIFIED archive transfer and remote compile; dispatcher PID 3890932, fit PID 3890946, GPU 7, log step 50; real-checkpoint source-only smoke and independent P0/P1 review passed after targeted R02 gradient fix. No classifier or TX labels used in training.

## Source screen result

300 fresh source V RX1 packets, 100/day. Low urban correct: direct 173, R17 276, independent real gain 167, R07 action parent 277, R02 candidate 274. Candidate vs R17 repaired 1, harmed 3, net -2, halves 0/-2, paired bootstrap 95% interval [-6,+2] packets; vs R07 parent net -3. Clean candidate and R17 both 299/300. Failed preregistered promotion; no formal target test. Source V and historical target benchmarks previously exposed.

Training: 1500 updates, 24000 source U exposures, 904.72 seconds, peak CUDA allocation 580423680 bytes; R02/gain train, R07/R17 priors frozen. No TX/F access. DURA v1 matching screen/formal comparison remains outstanding. Independent score and fit in local readback.
