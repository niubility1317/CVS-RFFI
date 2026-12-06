# LoRa class-balanced n210_1 guard

- run_id：`20261128-phase1-lora-class-balanced-guard-s2026114169-r01`
- group_id：`phase1-lora-hard-margin-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed s4121 source class-balanced gate on n210_1, 300 physical packets.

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

n210_1：排除 s4065 和 s4113 两个面板共 600 个曝光包后，按 seed 2026114169 从剩余 1400 包无标签抽取 300，用于检查 clean 和 TX7。 固定 s4121 权重、八路、clean 与 low urban；两项面板全部预测冻结后再独立接真值。相对直通、R17、同契约实增益、适配 R69，低城区两固定半区各净增至少 2 包，clean 每个净变化至少 −2 包；报告所有 TX、重点 TX7 与配对不确定性。命令、资源、commit 与停止规则见 experiment.json。

## 独立评分

n210_1 排除已曝光 600 包后的新 300 包：低城区候选与实增益均 178/300，改对 2、改错 2、净 0，两半 −1/+1，95% 区间 −4 至 +4；clean 候选与实增益均 289/300、直通 293/300。TX7 的 45 包 clean 相对直通净 −4。 未通过预登记筛查规则，保留负结果，不进入正式完整矩阵。历史目标完整基准已曝光。
