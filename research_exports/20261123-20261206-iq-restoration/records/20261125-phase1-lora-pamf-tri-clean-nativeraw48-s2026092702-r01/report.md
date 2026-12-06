# LoRa PAMF-Tri 仅前 48 轮原主干辅助监督

- run_id：`20261125-phase1-lora-pamf-tri-clean-nativeraw48-s2026092702-r01`
- group_id：`phase1-pamf-lora-transfer`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

保持正式五源、W24 输入、原分类头与 96L+16REPL。位于同一源 RTL 留出诊断的 E48 辅助版证明单独原主干正确从 265/2400 至 957/2400，联合留出正确多 17 包而已见源少 62 包。新方案额外 CE 0.25 仅 E1–48，E49–96 原有监督，E97–112 原 REPL；从零训练，不继承权重。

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

N607 归档传输校验、编译和真实源 smoke 通过。GPU3 进程、命令行和训练日志已核实，前 48 轮原主干辅助项已开始产出数值。独立评分器等待合法冻结。发布使用已登记的本地 Git commit，上游推送因 HTTPS 故障待恢复后核对。

GitHub HTTPS 已恢复。同一归档提交推送到原上游，远端分支 OID 已独立核对一致。

## 实际主干监督截止核对

训练日志已到第 65 轮。原主干辅助项逐轮出现于 E1–48，E49 起已关闭。第 48 轮原主干 CE 为 1.07669，截至本次读回尚未使用 U。

## 正式同权重读数

E1–48 真实标签主干辅助，E49–96 原监督，E97–112 原 REPL，9856 步完整。第 108 轮源规则冻结。L 2800/2800，完整源 V 11783/12000；15 台未见接收机共 30000 包盲预测后独立 clean 真值评分，正确 28117/30000（93.7233%），macro-F1 93.7284%。比原 W24 少判对 29 包，距 95% 还差 383 包。
