# WiSig source packet moments DURA action and real gain

- run_id：`20261128-phase1-wisig-prior-moments-s2026114089-r01`
- group_id：`phase1-wisig-paired-residual-consistency`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Source-only joint R07/gain training with amplitude fourth/sixth moments and short complex lag correlations against clean source IQ.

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

检验源 IQ 指纹特征保持假设：原 DURA v1 独立副本中的 R07 与内部实增益联合训练，固定 R02、prior、R17 及对照；在原波形、双视图、clean 保持等源损失上，增加权重 0.2 的包级特征 MSE。特征为按包能量归一化的四阶／六阶幅度矩和 1、2、4、8 延迟复相关。合法源 U 1039 包、2450 MHz 两视图、1500 更新，不读取 F、TX、V 或目标；随机新增益、原 DURA 初始化，固定末步。真实 R69/R17 源 U batch20 首步及独立审查通过：独立矩损失和 R07／增益梯度有限非零，原对照参数独立，峰值约 416 MiB。非法输入、碰撞或非有限数停止，code commit 673011832，N607 路径和命令见 experiment.json。
