# WiSig joint DURA R07 action and prior real-gain source training

- run_id：`20261128-phase1-wisig-prior-action-s2026114049-r01`
- group_id：`phase1-wisig-paired-residual-consistency`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Update R07 estimator initialized from fixed DURA v1 jointly with bounded real gain inside DURA prior/CG, source U only and matched 2450 MHz residual views.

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

新假设：将 WiSig 合法源 U 双扰动上的信道估计器与 DURA 两阶段先验后的实增益联合优化，观察困难目标识别能否改善。初始化来自原 DURA v1 的独立副本和新随机增益；只训练 R07 与增益，R02、先验、R17、原 graph/RR 对照冻结。源 U 共 1039 个，五源 RX 均衡批 20，2450 MHz residual/post-sync/noEQ 双视图，1500 更新；无 F、TX、V、目标或伪标签读取。损失为波形、双视图一致、clean 保持、频率平滑及源包对比；AdamW 增益 1e−4、R07 1e−5。非法输入、输出碰撞或非有限值即停止。真实权重五 RX batch 20 独立审查通过，R07 与增益梯度有限非零，R02/先验冻结、原 DURA 更新后输出逐位未变，峰值约 416 MiB。训练结果只固定权重，目标性能由独立评分判断。代码 commit 6ed22cde，N607 独立输出与命令见 experiment.json。
