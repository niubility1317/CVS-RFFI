# LoRa jointly trained restoration n210_1 guard

- run_id：`20261128-phase1-lora-group-clip-guard-s2026114329-r01`
- group_id：`phase1-lora-hard-margin-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed source-trained s4289 native R02/R07/R17/gain on n210_1, 300 physical packets.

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

## 固定权重复测预登记

n210_1：排除 s4065、s4113、s4169、s4225 共1200个已曝光包后，按 seed 2026114329 从剩余800包无标签均匀抽300，检查clean和TX7。 固定 s4289 权重、六路、clean 和 low urban；两面板全部预测冻结后独立接真值。相对直通、R17、实增益及适配R69，低城区两个固定半区各净增至少2包，clean各净变化至少−2包；报告各TX、TX7、同包改对改错和配对区间。已曝光开发面板 TX5 的35包相对实增益净−3，复测必须报告对应组别，不以均值掩盖。路径、命令、commit及停止规则见 experiment.json。

## 独立评分

n210_1 排除已曝光1200包后的新300包：低城区候选和实增益均186/300，改对9、改错9、净0，两半−2/+2，95%区间−8至+9；clean候选292、实增益289、直通293。TX5的35包低城区净−2，TX2净−2；TX7的32包clean相对实增益+3、相对直通−1。 未通过预登记困难场景规则；rtl_3 clean也未通过。TX5 在先前 b200_2 的35包净−3，三个接收机合计三个净损方向一致，不推断总体显著性。候选不进入正式矩阵，历史完整基准已曝光。
