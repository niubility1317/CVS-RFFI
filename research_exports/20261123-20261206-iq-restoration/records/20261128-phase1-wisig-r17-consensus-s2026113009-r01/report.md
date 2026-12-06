# WiSig 固定 R17 实增益双分支等权融合

- run_id：`20261128-phase1-wisig-r17-consensus-s2026113009-r01`
- group_id：`phase1-wisig-r17-consensus`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

对同契约源域训练的 urban 光谱增益和 R07 内部增益两个冻结恢复输出等权融合，不新增训练。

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

VERIFIED archive transfer and remote compile; dispatcher PID 3975667, predict PID 3975738, GPU 7; fixed parent checkpoint no-query smoke and independent P0/P1 review passed. No new training.

## Source screen result

300 fresh source V RX6 packets, 100/day. Low urban correct: direct 187, R17 262, real gain 161, prior fusion 266, urban parent 262, R07 parent 259, consensus 260. Consensus vs R17 repaired 0, harmed 2, net -2, halves -1/-1, 95% paired interval [-5,0] packets; clean candidate and R17 both 298/300. Failed preregistered promotion. No formal target test. Parents selected on exposed source V and target benchmark historically exposed.

No new training: source-only urban parent 2000 updates, R07 parent 1500 updates, plus inherited R17/realgain costs. DURA v1 matched control and formal tests remain outstanding.
