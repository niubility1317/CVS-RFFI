# WiSig source packet waveform and moment regret

- run_id：`20261128-phase1-wisig-moment-regret-s2026114257-r01`
- group_id：`phase1-wisig-paired-residual-consistency`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Train R07/prior/gain from original DURA using source-only waveform and normalized packet-moment regret against fixed DURA.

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

检验对每个合法源 U 包同时约束波形与指纹统计相对 DURA 的退化。候选从原合规 DURA v1 独立初始化，新实增益，训练 R07 和两个 prior；R02、R17、原 Graph/RR 对照冻结。源 U1039、2450 MHz 双视图、1500 步，无 F/TX/V/目标；在原训练损失和2倍逐包波形正误差差值上，加0.2倍逐包归一化高阶幅度矩及短时复相关的正误差差值。非法输入、非有限值、碰撞停止。真实源U batch20独立审查：矩约束对增益、R07、两先验梯度有限，原对照无梯度；初始路径微小数值差使两视图各9/20包触发零阈值，需在结果分析保留。N607命令、路径、commit 6ccb964c见 experiment.json。
