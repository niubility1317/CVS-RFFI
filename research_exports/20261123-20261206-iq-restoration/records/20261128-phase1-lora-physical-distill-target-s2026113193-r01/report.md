# LoRa physical-teacher real-gain target screen

- run_id：`20261128-phase1-lora-physical-distill-target-s2026113193-r01`
- group_id：`phase1-lora-physical-distill-target-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Frozen R07 and real gain trained with source physical teachers and E104 supervision, evaluated on disjoint target panel.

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

历史曝光 b200_2，新 300 包排除前两轮 600 包。原生 Full 两景五路固定后独立本机 ZIP 评分。低城区候选 183/300，实增益 188/300，适配 R69 142/300；对实增益改对 1、改错 6、净 −5，两半 0/−5、95% 配对区间 −11 至 0。clean 候选和实增益均 299/300。未达门槛。对适配 R69 净 +41，后者与固定 WiSig DURA v1 不同。逐 TX 见 groups.json，LoRa 无逐包日期；同包历史对照一致性见 historical-agreement.json。

父版权重源 L/U 训练 1500 步，冻结 E104，U 接受 7001 次伪标签，训练峰值 8482987008 bytes，源训练 1336.82 秒，Full 配对准备 26.44 秒。历史目标已曝光，三轮共 900 筛查包从保留子集排除。
