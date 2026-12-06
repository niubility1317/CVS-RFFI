# LoRa 全前导 ±2 微秒源训练窗口时移

- run_id：`20261125-phase1-lora-pamf-tri-clean-timing98-s2026092702-r01`
- group_id：`phase1-pamf-lora-transfer`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

96L+16 完整 REPL 的首部相位+clean CE 约束候选。仅前96轮有标签输入，从原 1 MHz 包中取 ±2 微秒真实邻窗，各 12.5%，75% 中心窗。独立采样 RNG，V、U、REPL 与目标仍为原中心。无星地增强。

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

## 启动状态

Git 分支 OID、归档、远端编译和真实源 smoke VERIFIED。唯一时移行已产出训练日志，独立评分器等预登记源域晋级。
