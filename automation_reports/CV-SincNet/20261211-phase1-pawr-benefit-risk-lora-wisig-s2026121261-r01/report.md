# PAWR-Net 逐包学习纠错收益与误修正风险

- run_id：`20261211-phase1-pawr-benefit-risk-lora-wisig-s2026121261-r01`
- group_id：`pawr-packet-branch-selection`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Freeze the category-preserving IQ parent and both independently trained branches. Learn signed utility and separate gain/harm for switching to the other endpoint and two positive amplitude corrections.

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

## 原运行结论

真实权重无 query 验证通过，两侧拟合及三个历史面板的预测冻结。新面板准备阶段独占写入找不到场景目录。原输出保留，新面板预测和两侧全部独立评分在 [r02](../20261211-phase1-pawr-benefit-risk-lora-wisig-s2026121261-r02/report.md) 完成。原训练、旧面板预测逐份核对一致。
