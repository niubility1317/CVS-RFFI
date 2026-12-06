# WiSig 增强模拟作用探针的 R07 实增益续训

- run_id：`20261128-phase1-wisig-r07-probe-continue-s2026113097-r01`
- group_id：`phase1-wisig-r07-source-probe-continuation`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

从源域 F-free 探针监督父版权重续训，增强训练期已知模拟信道作用约束，筛查同时比较原 DURA v1 和父版。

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

VERIFIED archive transfer and remote compile; dispatcher PID 4086271, fit PID 4086284, GPU 7, source U action-probe continuation fit step 1 logged. Independent P0/P1 review and real-checkpoint no-query smoke passed, including nine prediction modes and fixed DURA v1.

## Source screen result

300 fresh RX4 source V packets, 100/day. Low urban correct: direct 177, R17 257, fixed DURA v1 255, real gain 156, probe parent 260, continued fusion 258. Fusion vs R17 repaired 3, harmed 2, net +1, halves +1/0, 95% paired interval [-3,+5]; vs fixed DURA repaired 17, harmed 14, net +3, interval [-8,+14]; vs probe parent repaired 0, harmed 2, net -2. Clean fusion/R17/DURA/parent all 297/300. Failed preregistered promotion; no formal target test. Parent/source V and historic target benchmarks exposed.

Training: 1500 updates x16 U, 24000 source U exposures, 879.93 seconds, peak CUDA 613744128 bytes; 139395 gain parameters, plus probe parent 1500 x16 and ancestor action parent 1500 x16, other inherited costs separate. No F/TX training reads. Simulated channel action supervision is training-only.
