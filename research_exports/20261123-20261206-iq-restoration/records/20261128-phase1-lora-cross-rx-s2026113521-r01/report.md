# LoRa labeled source cross-receiver consistency

- run_id：`20261128-phase1-lora-cross-rx-s2026113521-r01`
- group_id：`phase1-lora-hard-margin-physical`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Continue source-only s3337 R07 and gain using one same-TX labeled source L example from each source RX per batch and frozen E104 cross-RX KL.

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

## 启动证据

使用合法源 L 标签，在每批选择一个源 TX 类别并在五个源接收机各取一包，额外施加冻结 E104 的跨 RX 预测一致性；源 U 使用 0.95 clean 伪标签，不读取 U TX/V/目标。固定 s3337 来源，继续训练 R07 和增益，R02/R17 prior/E104 冻结。独立检查确认选出的 2500 L 在 10 类×5 RX 每格 46–54 包；真实权重 batch 10 首步 KL 项单独梯度有限非零，峰值显存 9070952960 字节。N607 发布 VERIFIED、编译 PASS，dispatcher PID 230027、worker PID 230082、GPU 5，源信道生成日志增长。固定 1500 步后目标筛查 s3537。
