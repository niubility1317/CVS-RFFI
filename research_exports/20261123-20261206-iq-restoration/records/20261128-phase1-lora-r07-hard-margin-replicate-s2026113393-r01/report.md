# LoRa hard-margin fixed candidate second receiver replication

- run_id：`20261128-phase1-lora-r07-hard-margin-replicate-s2026113393-r01`
- group_id：`phase1-lora-hard-margin-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 登记状态以 events.jsonl 和下方独立证据为准

## 目的与对照

Replicate frozen s3337 on target b200_mini_2, 300 blind fixed packets, same historical Full channel and matched controls.

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

结果及范围见下方实验记录和评分产物；逐 RX/day/TX 等分组按实际覆盖披露。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## 目标跨接收机复测

b200_mini_2 预先盲选 300 包，使用与开发面板完全相同的冻结 s3337 权重；六路 clean 和低城区预测完成后本机独立 ZIP 评分。低城区候选 197/300，实增益 200/300，LoRa 适配 R69 155/300，父版 200/300。相对实增益改对 1、改错 4、净 −3，两半 −1/−2，95% 配对区间 −8 至 +1；相对父版也净 −3。clean 六路均 298/300。未通过预登记复测条件，停止该版权重扩展。

逐 TX 保存于 project:/local_artifacts/20261128-phase1-lora-r07-hard-margin-replicate-s2026113393-r01/readback/groups.json；对实增益的 4 次改错分别发生在 TX 标签 0、2、7、8，各一包。无逐包日期。此 RX/物理包先前未用于本目标筛查，历史全量基准已经曝光；LoRa 适配 R69 是 LoRa 源训练模型，身份与 WiSig 固定 DURA v1 不同。

原始直通及实增益两景预测均与历史 Full 存档的相同 300 包逐条一致；见 readback/historical-agreement.json。
