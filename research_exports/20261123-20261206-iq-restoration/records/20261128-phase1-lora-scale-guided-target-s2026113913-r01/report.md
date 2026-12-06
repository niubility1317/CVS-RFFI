# LoRa guided spectral scaling target screen

- run_id：`20261128-phase1-lora-scale-guided-target-s2026113913-r01`
- group_id：`phase1-lora-hard-margin-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed source-guided s3905 real frequency gain on exposed b200_2 target panel.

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

## 目标独立评分

已曝光b200_2开发300包：低城区候选171/300、实增益173/300，改对2、改错4、净−2，两半−1/−1，配对95%区间−7至+3；clean299对300。TX2组31包clean净−1、低城区净−1；TX5/8组低城区各净−1。对父版净−8。未通过预登记规则，不进入正式矩阵。训练使用合法源L/U各500包，465 U clean伪标签达E104 0.95阈值，累计5553次伪标签使用，准备33.15秒、训练与特征369.65秒，新增68545参数，峰值680198656字节，继承父权重成本。
