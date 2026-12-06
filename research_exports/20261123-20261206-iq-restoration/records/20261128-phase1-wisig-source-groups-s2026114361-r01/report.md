# WiSig receiver-normalized unlabeled source physical groups

- run_id：`20261128-phase1-wisig-source-groups-s2026114361-r01`
- group_id：`phase1-wisig-paired-residual-consistency`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Train source-only DURA R07/prior/gain with source physical-group robust waveform and moment regret.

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

假设：统一保护合法源 U 中不同物理波形分布，可减少目标发射机间的得失冲突。对源 U 1039 包的10维IQ矩仅按源RX标准化，再以seed 2026114372、8组KMeans得到无标签物理伪组；逐包相对同路径固定DURA的波形和矩正误差，按当前批内源组进行log-mean-exp稳健聚合。分组仅训练时用，既不将其视为TX标签，也不在部署时读取RX或目标统计。R07、两个prior与新增益从原合规DURA初始化后训练1500步，R02/R17固定；F/TX/V/目标不读，禁止用目标结果调整阈值或选择权重。未经RX标准化的源聚类存在明显RX混杂，标准化虽减轻但不能证明身份分组。独立首步审查发现目标环境Torch→NumPy视图调用std的导入错误；已重建当前NumPy数组并定向复核，真实1039包八组均非空、批20组风险梯度有限，原参考冻结。完整推理参数5000569，含DURA、增益及条件R17；非法输入、空组、非有限值或碰撞停止。N607路径与commit 7052ad834见 experiment.json。
