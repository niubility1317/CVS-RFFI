# LoRa frozen R07 probe fusion target screen

- run_id：`20261128-phase1-lora-r07-probe-target-s2026113145-r02`
- group_id：`phase1-lora-r07-probe-target-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Freeze source-trained candidate and evaluate target b200_2 same packets against matched controls.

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

历史已曝光目标 b200_2 的 300 包，原生 8192 点 Full、clean 和低城区，冻结五路预测后本机独立读取官方测试 ZIP 真值。候选低城区 174/300，实增益 173/300，LoRa 适配 R69 139/300；clean 五路均 300/300。相对实增益改对 4、改错 3、净 +1，两半 +3/−2，95% 配对区间 −4 至 +6；未通过筛查门槛。相对 LoRa 适配 R69 净 +35，两半 +19/+16，区间 +18 至 +53；该对照不是 WiSig 固定 DURA v1。

本次直通与实增益在两个视图各 300 包的预测均与历史正式存档逐包一致。历史 full 测试已曝光；后续保留部分应排除本次物理包。逐发射机计数见本地 groups.json；数据集未提供逐包日期。r01 因启动器重复解析参数在创建运行目录前失败，r02 修复入口后完成，无目标 IQ 或标签在 r01 被读取。
