# LoRa balanced guided fixed-weight receiver replication

- run_id：`20261128-phase1-lora-balanced-guided-replicate-s2026113857-r01`
- group_id：`phase1-lora-hard-margin-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed source L/U guided s3825 global mixture on 300 pluto_2 packets, receiver unused in this goal.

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

## 固定权重复测评分

历史完整测试曝光；pluto_2 目标内首次使用的300个包。低城区候选190/300、实增益190/300，改对1、改错1、净0，两半0/0，配对95%区间−3至+3；clean两者均271/300，直通272/300。TX 3组28包净−1，TX 6组42包净+1；TX 8组29包 clean 两者均0/29，属于该面板原有严重 clean 识别困难，须披露。未通过预登记门槛，不进入正式矩阵；本目标新增pluto_2 300包曝光。
