# LoRa clean-aware fixed-weight n210_1 guard

- run_id：`20261128-phase1-lora-clean-listwise-guard-s2026114113-r01`
- group_id：`phase1-lora-hard-margin-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed s4073 direct/realgain/s3337 candidate on n210_1 300 sampled physical packets.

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

n210_1：排除 s4065 已曝光的 300 包后，按 seed 2026114113 从剩余 1700 包无标签均匀抽 300，检查先前 TX7 clean 退化；历史完整基准已曝光。 固定 s4073 权重、八路和 clean／low urban 两视图；两项面板全部预测冻结后才连接真值。相对直通、R17、同契约实增益、适配 R69，low urban 两个固定半区各净增至少 2 包，clean 每个净变化至少 −2 包；报告 TX7 与其他 TX 分组和配对区间。路径、命令、commit 和停止规则见 experiment.json。

## 独立评分

n210_1 排除已曝光 300 包后的新 300 包：低城区候选 187/300、实增益 183/300，改对 4、改错 0、净 +4，两半 +3/+1，95% 区间 +1 至 +8；clean 候选 293/300、实增益 292/300、直通 295/300。TX7 的 26 包 clean 相对直通净 −3、相对 R17 净 −2。 未通过完整预登记筛查规则，保留固定权重和负结果，不进入完整正式矩阵。历史全量目标基准已曝光。
