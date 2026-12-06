# LoRa R07 与包级二维实增益

- run_id：`20261128-phase1-lora-r07-packet2d-s2026113057-r01`
- group_id：`phase1-lora-r07-packet-context-gain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

源 L/U Full 低城区配对与冻结 E104 指导，联合训练 R07 和跨 chirp 上下文二维实增益；筛查包含 LoRa 适配 R69。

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

VERIFIED archive transfer and remote compile; dispatcher PID 4043767, fit PID 4043783, GPU 5; real source L/U checkpoint smoke and independent review passed, fit step 50 logged.

## Source screen result

300 fresh b200_mini_1 source V packets. Low urban correct: direct 138, native R17 93, real gain 199, adapted R69 139, 2D fusion 193. Fusion vs real gain repaired 8, harmed 14, net -6, halves -3/-3, 95% paired interval [-15,+3] packets. Clean fusion and real gain both 297/300. Failed preregistered promotion, no formal target test. E104/source V and historic target results exposed.

Training: 1500 updates, 3000 source L and 3000 U exposures, 2807 accepted U pseudo labels, frozen E104; 963.82 seconds, peak CUDA 3321077760 bytes, 139395 gain parameters; inherited R07 and realgain costs separate. LoRa adapted R69 is independently source-trained, not the fixed WiSig checkpoint.
