# LoRa E104-guided real spectral scaling

- run_id：`20261128-phase1-lora-scale-guided-s2026113905-r01`
- group_id：`phase1-lora-hard-margin-physical`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

New packet-conditioned bounded real gain on frozen realgain recovery, trained with source L labels and E104 source U pseudo-labels.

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

## 启动核验

N607 GPU5 dispatcher 544343、worker 544391。真实源L/U 4+4、冻结E104与父权重的独立审查通过：LoRa基准谱增益初值1、初始输出与基准最大误差2.22e−6，识别梯度有限非零，峰值701328896字节。500 L真标签/500 U clean伪标签，训练读取U真值/V/目标为零；固定1500步后筛查s3913。归档 VERIFIED、编译 PASS。WiSig对应DURA频谱实增益s3897目标预测GPU7已启动。
