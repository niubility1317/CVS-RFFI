# LoRa diverse 2D real-gain target screen

- run_id：`20261128-phase1-lora-r07-2d-diverse-target-s2026113313-r01`
- group_id：`phase1-lora-2d-diverse-target-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Frozen same-contract 2D real gain and R07 trained on expanded RX-balanced source L/U, target evaluation.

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

## 目标小规模筛查

历史曝光 b200_2 新 300 包，排除前四轮 1200 包；原生 Full 两景五路预测固定后本机 ZIP 独立评分。低城区候选和实增益均 177/300，适配 R69 为 144/300；相对实增益改对 2、改错 2、净 0，两半 −1/+1，95% 区间 −4 至 +4。clean 五路均 300/300。未通过预登记净收益门槛。逐 TX 见 groups.json；数据集无逐包日期。历史同包直通/实增益预测一致性见 historical-agreement.json。

源训练 1500 步，RX 均衡的 2500 L/5000 U 物理源包，冻结 E104 使用源 L 标签及 6910 次接受 U 伪标签，训练峰值 8994170368 bytes、训练 1369.37 秒、源 Full 配对准备 207.75 秒。源清洁波形仅用于训练物理教师选择；U TX 标签隐藏。历史目标已曝光，本轮同 RX 五面板共 1500 包从保留子集排除，该 RX 余 500 包。
