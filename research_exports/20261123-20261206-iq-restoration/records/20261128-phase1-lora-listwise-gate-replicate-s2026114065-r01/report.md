# LoRa listwise fixed-weight n210_1 replication

- run_id：`20261128-phase1-lora-listwise-gate-replicate-s2026114065-r01`
- group_id：`phase1-lora-hard-margin-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Replicate fixed s4033 candidate on goal-unused target receiver n210_1 using 300 randomly selected physical packets.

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

## 预登记复测

固定 s4033 权重和八路推理；注册目标接收机 n210_1 包含 2000 个 Full 包，此 RX 尚未参与本目标筛查，固定 seed 2026114065 无标签均匀抽取 300 包，半样本 seed 2026114068。原历史完整基准已曝光；不将本次称为全新盲测。clean 和 low urban 全部预测固定后独立真值评分；相对直通、R17、同口径实增益和适配 R69，低城区两半各净增至少 2 包且 clean 各净变化至少 −2 包才通过，报告各 TX 及配对区间；严重退化需明确记录。输出、命令、commit、停止规则见 experiment.json。

## 固定权重复测结果

n210_1 新 300 个本目标物理包：低城区候选 169/300、实增益 167/300，改对 3、改错 1、净 +2，两半 0/+2，配对 95% 区间 −2 至 +6。clean 候选和实增益均 284/300，直通 289/300，候选相对直通净 −5，未通过 clean 门槛；TX7 的 34 包 clean 相对直通净 −6（−17.65 个百分点），TX3 净 +1，不能用总均值掩盖。低城区 TX2 对实增益净 −1，TX3 +1、TX6 +2。固定权重复测未通过，不进入正式完整矩阵；历史全量基准已曝光。
