# LoRa R17 先验与锚点实增益联合训练

- run_id：`20261128-phase1-lora-r17-prior-joint-s2026112941-r01`
- group_id：`phase1-lora-r17-prior-anchor-gain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

冻结 LoRa 原生实增益、R02、R07 与 E104，以源 L/U Full 低城区配对联合训练 R17 三个先验和三方向实增益。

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

VERIFIED: archive transfer and remote compile passed; dispatcher PID 3861697; fit PID 3861918; GPU 5; source Full generation and fit step 1 logged. Independent P0/P1 review and real-checkpoint no-query smoke passed. Target evaluation remains pending.

## Source screen result

300 fresh source V b200_mini_1 packets. Low urban correct: direct 139, native R17 91, real gain 190, fusion 187; fusion versus real gain repaired 2, harmed 5, net -3, halves -1/-2, paired bootstrap 95% interval [-8,+2] packets. Clean candidate 297/300 and real gain 298/300, net -1. Failed preregistered promotion; no formal target test. E104 source V selection and historical target benchmark were previously exposed.

Training: source Full 512 L + 512 U, 1500 updates, 3000 exposures per role, 2785 U pseudo labels accepted, frozen E104, preparation 29.78 seconds, training 950.58 seconds, peak CUDA allocation 2404295680 bytes. Source L uses real labels; U true labels hidden. DURA v1 matching screen/formal comparison remains outstanding. Independent score and fit copied to local readback.
