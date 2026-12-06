# WiSig 七景均衡模拟作用监督

- run_id：`20261128-phase1-wisig-r07-multiscene-probe-s2026113105-r01`
- group_id：`phase1-wisig-r07-multiscene-source-probe`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

从源域 F-free 探针父版续训，每步对源 U 的 clean 和六种 practical 场景均衡采样并监督模拟信道作用。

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

VERIFIED archive transfer and remote compile; dispatcher PID 4108155, fit PID 4108283, GPU 7, source U balanced seven-scene fit step 1 logged. Independent P0/P1 review and real-checkpoint no-query smoke passed; no F/TX training access.

## Source screen result

300 fresh RX8 source V packets, 100/day. Low urban correct: direct 197, R17 263, fixed DURA v1 273, real gain 180, probe parent 264, seven-scene fusion 264. Fusion vs R17 repaired 2, harmed 1, net +1, halves 0/+1, 95% paired interval [-2,+5]; vs fixed DURA repaired 11, harmed 20, net -9, halves 0/-9, interval [-20,+2]; vs probe parent repaired 1, harmed 1, net 0. Clean fusion/R17/DURA/parent all 296/300. Failed preregistered promotion; no formal target test. Source V and historic target benchmark exposed.

Training: 1500 updates x14 U, 21000 source U exposures (3000 per scene), U pool 52604, 907.40 seconds, peak CUDA 564073984 bytes; 139395 gain parameters; plus probe parent and ancestor each 1500 x16 U, inherited R17/realgain costs separate. No F/TX training reads; simulated action is training-only.
