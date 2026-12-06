# LoRa R07 实增益同包对比固定权重跨接收机复测

- run_id：`20261128-phase1-lora-r07-contrast-replicate-s2026113001-r01`
- group_id：`phase1-lora-r07-contrast-replication`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

复用已冻结且源 b200_mini_1 初筛通过的 R07 实增益同包对比权重，在 pluto_1 全新 300 源 V 包复测，不训练。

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

VERIFIED archive transfer and remote compile; dispatcher PID 3966810, predict PID 3967241, GPU 5; fixed parent checkpoint no-query smoke and independent P0/P1 review passed. No new training.

## Source replication result

Fixed parent weights; 300 fresh source V pluto_1 packets. Low urban correct: direct 139, native R17 66, real gain 190, fusion 182; fusion vs real gain repaired 5, harmed 13, net -8, halves -5/-3, paired bootstrap 95% interval approximately [-16,0] packets. Clean fusion and real gain both 299/300. Replication failed. Original b200_mini_1 screen gave net +5 (95% interval [-2,+12]); hence benefit did not replicate across receivers and target formal testing is not started. Source V and historic target benchmark previously exposed.

No new training. Parent source-only E104-guided training 1500 updates, 3000 exposures per role; weight and full proof remain in parent run. DURA v1 matched control and target screen/formal comparison remain outstanding. Independent score in local readback.
