# LoRa 实增益与 R02 修正的识别监督逐包门控

- run_id：`20261128-phase1-lora-r17-packet-gate-s2026112993-r01`
- group_id：`phase1-lora-r17-packet-gate`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

冻结原生实增益和源筛查过的 R02 实增益修正，使用源 L 标签与 U 伪标签训练逐包门控，接收原默认头 E104 指导。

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

VERIFIED archive transfer and remote compile; dispatcher PID 3957333, fit PID 3957344, GPU 5; real-checkpoint no-query smoke and independent P0/P1 review passed; source training exceeded step 1450.

## Source screen result

300 fresh source V b210_1 packets. Low urban correct: direct 151, native R17 78, real gain 194, frozen R02 parent 192, gate 194; gate vs real gain repaired 0, harmed 0, net 0, halves 0/0, 95% paired interval [0,0] packets. Against R02 parent repaired 8, harmed 6, net +2, halves -1/+3. Clean candidate and real gain both 298/300. Failed preregistered promotion. Parent had net -9 in its exposed source screen; E104 and target benchmark historically exposed. No formal target test.

Gate training: source Full 512 L +512 U, 1500 updates, 3000 exposures per role, 2764 U pseudo labels accepted, frozen E104; preparation 28.81 seconds, training 704.24 seconds, peak CUDA allocation 230498816 bytes, 11041 new parameters. Plus R02 parent and original inherited costs. U truth hidden. DURA v1 matched control and formal tests remain outstanding.
