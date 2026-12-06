# LoRa PAMF-Tri W24 RTL 源接收机留出小对照

- run_id：`20261125-phase1-lora-pamf-native24-source-rtlholdout-s2026092702-r01`
- group_id：`phase1-pamf-lora-transfer`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

同一 LoRa 固定物理划分，使用合法源 L 中的四台非 rtl_1 接收机 2240 包，在本机只训练 48 轮监督，从零训练 W24 原版和 ±0.5 原生样点训练增强版。两个检查点都冻结后一次完整源 V 读数，按 2400 条留出接收机与 9600 条已见接收机报告。诊断不访问 U 或目标，不向正式五源训练继承参数。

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
