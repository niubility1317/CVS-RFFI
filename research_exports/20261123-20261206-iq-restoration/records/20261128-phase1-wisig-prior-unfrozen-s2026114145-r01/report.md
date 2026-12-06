# WiSig source moments with trainable DURA action and prior

- run_id：`20261128-phase1-wisig-prior-unfrozen-s2026114145-r01`
- group_id：`phase1-wisig-paired-residual-consistency`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Jointly train DURA R07, both prior modules and new real gain using source IQ waveform, paired views and packet moments; initialize DURA from original legal checkpoint.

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

假设：联合更新 DURA R07 与两阶段 prior，使源 IQ 矩保持约束可以直接塑造物理求解中的先验。候选从原合规 DURA v1 独立副本初始化，不继承已有目标筛查候选权重；训练 R07、两个 prior 和新实增益，R02/R17 及原始 graph/RR DURA 对照冻结。合法源 U1039 包、2450 MHz 双视图、无 F/TX/V/目标；原波形、双视图、clean 保持及权重 0.2 的四／六阶幅度矩和短时复相关，1500 步；增益 LR1e−4，R07 与 prior LR1e−5。非法输入、梯度非有限、输出碰撞停止。N607 路径、命令、commit 46d9bdb3d 见 experiment.json；目标性能须另行冻结后独立评分。
