# WiSig 模拟信道探针监督的 R07 与包级实增益

- run_id：`20261128-phase1-wisig-r07-probe-action-s2026113073-r01`
- group_id：`phase1-wisig-r07-source-probe-gain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

使用原 R07 源模拟器生成的 U 波形及其已知模拟作用，训练 R07 和共享二维实增益；已知作用仅在训练期使用。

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

VERIFIED archive transfer and remote compile; dispatcher PID 4062427, fit PID 4062510, GPU 7, source U action-probe fit step 1 logged. Independent P0/P1 review and real-checkpoint no-query smoke passed; simulator action is training-only.

## Source screen result

300 fresh RX6 source V packets, 100/day. Low urban correct: direct 174, R17 263, fixed DURA v1 250, real gain 162, R07 parent 265, probe fusion 266. Fusion vs R17 repaired 3, harmed 0, net +3, halves +2/+1, 95% paired interval [0,+7]; vs fixed DURA repaired 26, harmed 10, net +16, halves +5/+11, 95% interval [+5,+28]; vs R07 parent net +1. Clean all 300/300. Failed preregistered promotion, no formal target test; source V and historical target results exposed.

Training: 1500 updates x16 U, 24000 source U exposures, 913.10 seconds, peak CUDA 612721152 bytes; 139395 gain parameters; plus source R07 parent 1500 x16 U and inherited costs. No F/TX training reads. Known simulated action supervision is training-only, not available at inference.
