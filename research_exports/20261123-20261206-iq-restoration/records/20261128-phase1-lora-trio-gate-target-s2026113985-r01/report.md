# LoRa three-restorer packet gate target screen

- run_id：`20261128-phase1-lora-trio-gate-target-s2026113985-r01`
- group_id：`phase1-lora-hard-margin-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Fixed s3977 source-guided trio gate on exposed b200_2 development panel.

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

已曝光 b200_2 开发 300 包；低城区候选 175/300，实增益 173/300，同包改对 3、改错 1、净 +2，两半 +1/+1，配对 95% 区间 −1 至 +6 包；相对父版净 −4。clean 候选 299/300、实增益 300/300。低城区 TX0、TX1、TX3 各净 +1，TX8 净 −1；clean TX2 净 −1，详见 tx-groups.json。未达到预登记两半门槛，不进入正式测试。权重由合法源 L/U 和冻结 E104 指导训练，源域只用于训练和固定权重；历史完整测试及本开发面板已曝光。源训练 1500 步、通道生成 261.00 秒、特征与拟合 525.46 秒、路由器 4291 参数、训练峰值 180475392 字节；完整推理成本尚未测量。
