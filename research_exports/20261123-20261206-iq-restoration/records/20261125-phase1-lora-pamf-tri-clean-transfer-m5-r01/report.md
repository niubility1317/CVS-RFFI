# LoRa PAMF-Tri clean 双分辨率与原读出监督

- run_id：`20261125-phase1-lora-pamf-tri-clean-transfer-m5-r01`
- group_id：`phase1-pamf-lora-transfer`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

由已冻结 E140 的分支叉接诊断发起。用相同 1 ms 和物理包，原始 Tri 读 384/512 点，对齐分支保留真实 256 点。额外匹配原 Tri 默认读出的真实 L 辅助 CE，权重 0.25。原联合默认读出、固定重排、三视图和六次 REPL 前向继续运行。五行均为单种子 8 轮 704 步，仅源域。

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

## 已核实状态

N607 控制器、源训练进程和增长日志已核实。双分辨率实际 384/512 点进入原 Tri 路径，原 256 点来自同包供对齐分支。此运行只做源诊断。

## 已核实结果

5 行全部结束。双分辨率 384 最佳 V 74.650% 出现在 E0，E8 为 74.225%；同结构加原始分支辅助 CE 也未超过 E0。旧 E140 权重有历史星地增强，只保留作历史诊断。
