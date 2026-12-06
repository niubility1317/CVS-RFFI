# LoRa expanded-source packet gate target development screen

- run_id：`20261128-phase1-lora-expanded-gate-target-s2026113673-r01`
- group_id：`phase1-lora-hard-margin-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed expanded-source gate s3665 selects fixed realgain or s3337 using current-packet frozen E104; includes smaller s3601 gate as exploratory control.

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

## 独立目标评分

已曝光 b200_2 开发面板，300 对同包：低城区直通 140、R17 90、实增益 173、适配 R69 139、父版 179、小源门控 178、扩源门控 178；clean 七路均 300/300。对实增益改对 5、改错 0、净 +5，两半 +3/+2，配对 bootstrap 95% 区间 +1 至 +10；对父版净 −1，对小源门控净 0。四个预登记主要对照均过筛；逐 TX 未见相对实增益的改错，见 tx-groups.json。历史完整测试及本开发面板已曝光；此处仅准许固定权重进入跨 RX 新包复测 s3697，尚无正式矩阵结论。
