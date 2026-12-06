# LoRa broad-source class-balanced joint restoration

- run_id：`20261128-phase1-lora-broad-balanced-restore-s2026114385-r01`
- group_id：`phase1-lora-hard-margin-physical`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Train original R02/R07/R17 and new gain with 2800 source L, 5000 source U and 3000 updates; actual target test preregistered separately.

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

## 最小预登记

原合规LoRa R02/R07/R17和实增益源模型，新增实增益随机初始化；L_s 2800包（5 RX×10类×56）、U_s 5000包（每RX1000），每包一个源低城区观测，冻结E104指导L真标签与U置信度0.95伪标签，U真实标签、V及目标不读取。3000步联合训练，固定最终步，独立目标筛查另见 s4393。N607首个显存至少14 GiB的GPU；运行CWD、命令、commit、路径、输出和系统故障停止规则见experiment.json。独立审查和真实源L/U批次前向反向通过。
