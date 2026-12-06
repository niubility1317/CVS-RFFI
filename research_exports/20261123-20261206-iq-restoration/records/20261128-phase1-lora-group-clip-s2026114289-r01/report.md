# LoRa joint native restoration with per-module gradient clipping

- run_id：`20261128-phase1-lora-group-clip-s2026114289-r01`
- group_id：`phase1-lora-hard-margin-physical`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Train original native R02/R07/R17 and newly seeded gain on authorized LoRa source data with separate per-module norm clipping.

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

检验分模块梯度裁剪能否改善联合训练：从原同契约 LoRa R17 初始化 R02/R07/三个prior，新增 seeded 实增益；合法源L250/U2500、每批五源RX各一L/U、冻结E104指导，U真值/V/目标不读，1500步。保持上版源损失及学习率，R02、R07、全部prior、增益分别裁剪范数1；少模块梯度、非有限值、非法输入或碰撞停止。真实源batch10独立审查：四组参数无重复且覆盖完整，裁剪前范数分别约0.576/0.189/0.00378/17.30，裁剪后约0.576/0.189/0.00378/1，峰值12.40 GiB；启动空闲门槛14 GiB。源域仅固定最终权重，目标测试独立判断；命令和commit fdeec101见 experiment.json。
