# LoRa explored joint R02/R07/R17 fusion fresh retraining

## 重新训练预登记

采用已探索 s4337 的联合 R02/R07/R17 与实增益配方，但不加载 s4337 候选权重；从合法原生源 R17 初始化物理模块，新 PacketR17Gain 以 seed 2026114689 重新初始化，独立训练 R02、R07、先验及增益共 1500 步。源 L 500 包及 U 2500 包，L 用真实标签，U 使用冻结 E104 的 clean 伪标签、阈值 0.95，隐藏 U TX；不读源 V 或目标。最后一步固定直接进入用户要求的正式 15 RX × 七景测试。已有目标筛查的收益和退化、训练权限、来源与曝光见 `project:/automation_reports/CV-SincNet/20261129-phase1-best-fusion-retrain-r01/preregistration.md`；运行命令、独立输出和停止规则见 experiment.json，commit `335c29857968903700b2be7f5ebf6ed29f556065`。原配方真实权重 source-no-query 烟测已完成，本次独立 P0/P1 复核无阻断项。

- run_id：`20261129-phase1-lora-best-retrain-s2026114689-r01`
- group_id：`phase1-lora-hard-margin-physical`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Reproduce explored s4337 source-class-balanced joint restoration, using fresh gain seed 2026114689 and only original lawful source R17 initialization.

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
