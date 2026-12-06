# LoRa spectral-context rtl_2 replicate

- run_id：`20261128-phase1-lora-spectral-route-replicate-s2026114217-r01`
- group_id：`phase1-lora-hard-margin-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed s4177 source spectral gate on rtl_2, 300 physical packets.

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

rtl_2：登记的2000包中按 seed 2026114217 无标签均匀抽300，本目标此前未筛查此RX；历史全量基准已曝光。 固定 s4177 权重、八路、clean 与 low urban；两个面板全部预测冻结后独立接真值。相对直通、R17、实增益、适配R69，低城区两个固定半区各净增至少2包，clean每个净变化至少−2包；报告所有TX、TX7及配对区间。命令、资源、commit与停止规则见 experiment.json。

## 独立评分

rtl_2 本目标新300包：低城区候选174/300、实增益175/300，改对1、改错2、净−1，两半−1/0，95%配对区间−5至+2；clean两者均272/300。低城区TX1、TX3各净−1，TX4净+1。 未通过预登记困难场景筛查规则，保留负结果，不进入正式完整矩阵。历史目标完整基准已曝光。
