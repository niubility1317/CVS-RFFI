# LoRa source-class-balanced joint restoration with clean protection

- run_id：`20261128-phase1-lora-balanced-restore-s2026114337-r01`
- group_id：`phase1-lora-hard-margin-physical`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Train original R02/R07/R17 plus new real gain using balanced lawful source L classes, class-robust source recognition and clean direct-relative class protection.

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

## 预登记

针对多个接收机的TX损伤线索，统一保护全部十个源类别：从每个源RX每个L真类各抽10包，共L500；另每RX抽500个U，共2500。每批从十类均匀抽5个不同L类分别分配5个源RX，加5个U clean E104≥0.95伪标签；按当前源类计算低城区识别稳健项及clean输出相对直通的正CE差稳健项。原native R02/R07/三个prior及新seeded gain联合训练1500步，模块分别裁剪1，冻结实增益教师与E104；不读U真值、V或目标，不对任何测试TX单独加权、不按目标挑初始化。源元数据实际每RX每类56个L，U不含真值字段。真实batch10首步曾发现NumPy类别标量GPU比较使掩码为空的P1；已转Python int并定向复核，五组非空、损失和所有模块梯度有限，峰值12.49 GiB、GPU空闲门槛14 GiB。非法输入、非有限值、缺梯度或碰撞停止；N607路径、命令、commit 639677959见 experiment.json。
