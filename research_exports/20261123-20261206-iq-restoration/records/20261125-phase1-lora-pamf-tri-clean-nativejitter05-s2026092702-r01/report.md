# LoRa PAMF-Tri W24 有标签源包半样点时间增强

- run_id：`20261125-phase1-lora-pamf-tri-clean-nativejitter05-s2026092702-r01`
- group_id：`phase1-pamf-lora-transfer`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

使用已核实的 W24 同输入对照。以 1 MHz 原 IQ 的单样点敏感性和真实源包边界分布为依据，将完整有标签源包作 ±0.5 个样点的三次插值，再从同一坐标提取 384×8 主输入和 W24 首尾。只在 96 轮监督阶段使用，按每个方向 12.5%、未移位 75% 混合。原 16 轮 REPL 和 V/clean 均读取原对齐输入。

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

N607 单行训练 VERIFIED。Git 精确 OID、归档传输和远端编译均通过，真实源样本 smoke 包含四个移位 L 样本，零 U 真值或目标访问。实际 GPU3 worker 的 PID、CWD、命令行与日志已核实。已完成前 11 轮，合计 7603 次有标签源样本被半样点移位。独立评分器等待合格源冻结。

## 正式同权重读数

完成 96+16 轮、9856 步，实际监督阶段有 67153 个有标签样本次接受半样点插值，后 16 轮移位为零。E112 冻结，L 2800/2800，源 V 11762/12000。15 台未见接收机共 30000 条未移位 clean 盲预测后独立评分，正确 27962/30000、准确率 93.2067%、macro-F1 93.2104%。比原 W24 少判对 184 包，距 95% 还差 538 包。
