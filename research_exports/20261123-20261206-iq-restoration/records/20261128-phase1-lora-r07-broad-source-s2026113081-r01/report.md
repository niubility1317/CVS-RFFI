# LoRa 扩大五接收机源数据的 R07 实增益续训

- run_id：`20261128-phase1-lora-r07-broad-source-s2026113081-r01`
- group_id：`phase1-lora-r07-broad-source-gain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

从同契约 E104 指导的五源 RX 组稳健权重低学习率续训，扩大合法源 L/U 配对覆盖以检验跨接收机泛化。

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

VERIFIED archive transfer and remote compile; dispatcher PID 4073913, fit PID 4073986, GPU 5, source generation exceeded 1900/7500. Independent P0/P1 review and real-checkpoint batch10 no-query smoke passed; parent/source screening exposure documented.

## Source screen result

300 fresh b210_1 source V packets. Low urban correct: direct 151, native R17 74, real gain 185, adapted R69 149, broad-source fusion 187. Fusion vs real gain repaired 3, harmed 1, net +2, halves +1/+1, 95% paired interval [-2,+6] packets; vs adapted R69 repaired 60, harmed 22, net +38, interval [+20,+56]. Clean fusion and real gain both 298/300. Failed preregistered promotion; no formal target test. Source V, parents and historical target benchmark exposed.

Training: 2500 L and 5000 U source packets, 3000 updates x5 per role, 13766 U pseudo labels accepted, frozen E104; channel generation 246.35 seconds, training 2227.74 seconds, peak CUDA 7604564480 bytes, gain 11555 parameters. Plus group parent 1500 x5 and contrast ancestor 1500 x2 per role, inherited costs separate. LoRa adapted R69 is independently source-trained, not fixed WiSig DURA v1.
