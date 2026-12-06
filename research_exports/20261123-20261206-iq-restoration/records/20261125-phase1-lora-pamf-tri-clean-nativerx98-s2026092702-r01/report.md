# LoRa PAMF-Tri 原生首尾分支跨源接收机对比约束

- run_id：`20261125-phase1-lora-pamf-tri-clean-nativerx98-s2026092702-r01`
- group_id：`phase1-pamf-lora-transfer`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

只在原生首尾分支投影加入权重 0.04 的均衡跨源接收机对比，正样本为同 TX 且不同源 RX。保持每端 24 点、相邻相位差、原联合头和 96L+16 REPL。依据本机 E108 源权重的只读分析：相位投影使跨 RX 总匹配由 5706/12000 增至 6255/12000，但 Pluto_1 从 1061/2400 降至 910/2400，提示投影需更均衡地保留不同源 RX 的同类关系。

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

## 正式发布读回

N607 单行训练 VERIFIED。代码已推送原上游，归档传输和远端编译通过，真实源样本 smoke 通过，实际 worker 的 PID、CWD、命令行、GPU 和轮次均已核实。训练配置无目标路径。独立评分器等待合法源 V 冻结决定。

## 正式源域冻结结果

112 轮 9856 步完整，所有轮次记录了原生首尾跨源对比损失。第 108 轮冻结，源 L 2800/2800，源 V 11673/12000（97.275%），距离源门槛少 87 包。16 轮原 REPL 接受 20338/22528 个伪标签曝光。训练的目标读取、U 真值读取和星地增强批次均为零。无目标预测配置及产物。与相同输入的已登记 W24 源冻结相比少判对 108 包。
