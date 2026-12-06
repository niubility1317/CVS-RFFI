# LoRa R07 实增益与源域同包对比训练

- run_id：`20261128-phase1-lora-r07-packet-contrast-s2026112977-r01`
- group_id：`phase1-lora-r07-packet-contrast-gain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

冻结 LoRa 原生实增益、R02、R17 先验与 E104，以源 L/U Full 低城区配对联合训练 R07、实增益和同包对比损失。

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

VERIFIED archive transfer and remote compile; dispatcher PID 3935791, fit PID 3935811, GPU 5, source generation and fit step 1 logged. Independent P0/P1 review and real-checkpoint no-query smoke passed. Formal target evaluation pending.

## Source screen result

300 fresh source V b200_mini_1 packets. Low urban correct: direct 149, native R17 86, real gain 193, fusion 198; fusion vs real gain repaired 9, harmed 4, net +5, halves +2/+3, paired bootstrap 95% interval [-2,+12] packets. Clean fusion 297/300, real gain 298/300, net -1. Preregistered source threshold passed, interval includes zero; fixed-weight source replication on another receiver is necessary before target screening. E104 source V selection and historical target benchmark previously exposed.

Training: source Full 512 L + 512 U, 1500 updates, 3000 exposures per role, 2659 U pseudo labels accepted, frozen E104, preparation 29.40 seconds, training 946.55 seconds, peak CUDA allocation 3121440768 bytes. U true labels hidden. DURA v1 matching screen/formal control remains outstanding. Independent score and fit in local readback.
