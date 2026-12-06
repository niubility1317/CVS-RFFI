# WiSig source-only learned DURA-phase radial gain

- run_id：`20261128-phase1-wisig-learned-radial-s2026114521-r01`
- group_id：`phase1-wisig-paired-residual-consistency`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Train bounded real spectral gain around fixed WiSig DURA v1 using 5000 U packets and two generated lowurban views, with frozen R17 physical direction.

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

原固定DURA v1 Graph/RR与WiSig R17，新增零输出初始化的8×32频谱径向gain网络，逐频点相位沿DURA、正实倍数[0.75,1.25]。每5源RX各1000合法U、两条2450MHz低城区模拟观测；在源U以波形相对DURA正遗憾、clean保持和包矩训练3000步。DURA在训练和目标推理均作用于原始包；F/TX/V/target/伪标签训练读取均0。GPU按空闲显存选择；命令、commit、CWD、路径和停止规则见experiment.json。真实源batch20独立P0/P1审查通过；初始FFT往返最大波形差约9.31e−7，波形正遗憾约2.9e−9，可能产生微小初始梯度，分析需披露。目标600包筛查s4529预登记。
