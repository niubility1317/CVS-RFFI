# WiSig same-path source packet regret

- run_id：`20261128-phase1-wisig-samepath-regret-s2026114273-r01`
- group_id：`phase1-wisig-paired-residual-consistency`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Train R07/prior/gain from original DURA with source waveform and moment regret against a frozen same-eager-path unit-gain DURA reference.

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

检验用与候选一致的 eager prior/CG 与单位实增益计算原 DURA 独立固定参考，消除 Graph/RR 与 eager 差异对源逐包波形及矩正误差约束的影响。候选仅从原 DURA v1 初始化、训练 R07 和两个 prior 与新增益；源 U1039、2450 MHz 双视图、1500步，R02/R17固定，F/TX/V/目标不读。训练参考同路径，目标 DURA 对照仍原 Graph/RR。P0/P1 审查发现 clamp_min 在输入0处梯度为1；已改为 ReLU 并定向复核，真实源 batch20 两视图初始候选与参考逐位相同，两项 regret 值和对应梯度均为0，整体梯度有限。源输入违法、非有限值或输出碰撞停止；N607命令、资源与 commit 424a4348 见 experiment.json。
