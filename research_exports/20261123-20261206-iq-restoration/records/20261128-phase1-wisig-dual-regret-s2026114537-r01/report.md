# WiSig dual-physical-baseline source regret gain

- run_id：`20261128-phase1-wisig-dual-regret-s2026114537-r01`
- group_id：`phase1-wisig-paired-residual-consistency`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Train bounded real frequency weights between fixed DURA v1 and R17, source U only, source per-packet positive regret relative to lower waveform MSE baseline.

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

固定WiSig DURA v1 Graph/RR与源训练R17，新建逐频sigmoid实权重混合网络，输出两恢复波形的实权重频谱混合；初始偏向DURA（权重约0.982）。每源RX随机1000合法U共5000，两条2450MHz低城区模拟观测，以每包源clean对应DURA和R17两者较小波形MSE为正遗憾参考，联合clean保持和包矩损失训练3000步。F、TX、V、target和伪标签训练读取均0；训练及目标DURA/R17均直接读取逐包原始IQ。GPU按空闲显存选择，命令、commit、CWD、路径、停止规则见experiment.json。独立P0/P1审查与真实源U batch20首步通过；源波形误差只用于训练，不作为目标识别证据。目标600包筛查s4545已预登记。
