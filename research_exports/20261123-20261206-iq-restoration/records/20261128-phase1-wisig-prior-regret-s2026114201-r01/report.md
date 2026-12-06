# WiSig source per-packet DURA regret and trainable prior

- run_id：`20261128-phase1-wisig-prior-regret-s2026114201-r01`
- group_id：`phase1-wisig-paired-residual-consistency`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Train R07/prior/gain from original DURA with lawful source IQ moments plus per-packet positive waveform MSE regret against fixed DURA.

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

检验对合法源 U 每包加入相对固定 DURA 的正波形误差约束，能否减轻 DURA prior 联训的组别退化。候选从原合规 DURA v1 独立复制初始化，训练 R07、两个 prior 与新实增益；R02/R17 与原 Graph/RR 对照冻结。源 U1039 包、2450 MHz 两扰动视图，1500 步，无 F/TX/V/目标；保留源波形、双视图、clean、矩等损失，增加 2×mean(relu(候选逐包 clean MSE−固定 DURA 逐包 clean MSE))。非法输入、非有限值、碰撞停止。真实 source batch20 独立审查通过，原对照独立，梯度有限；初始 eager 和 Graph/RR 相差约几 e−6，零阈值 regret 已在部分包触发，作为数值影响记录，不视作性能提升。N607 命令和 commit 02b9690b 见 experiment.json。
