# LoRa joint R02 R07 R17 and real gain source training

- run_id：`20261128-phase1-lora-joint-all-s2026114233-r01`
- group_id：`phase1-lora-hard-margin-physical`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

From original same-contract LoRa R17, jointly train R02/R07/three priors and new real gain with authorized frozen E104 source supervision and direct clean retention.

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

检验联合微调原 LoRa 原生 R02、R07、三个 R17 prior 和实增益能否提升跨 RX 身份保持。只从原合规 native R17 初始化，实增益网络新 seeded 初始化、末层正态标准差 1e−4；冻结同契约 E104 与原实增益教师，不加载目标筛查后挑选的候选。源 L250/U2500、每步五源 RX 各一条 L/U、1500 步；授权 L 真标签和 U clean E104≥0.95 伪标签，U 真值/V/目标不读。源损失含身份、困难间隔、clean 对直通的 KL 与波形保持、信道作用及波形教师。R02/prior LR1e−6、R07 5e−6、增益5e−5；非有限值、输入违规或必要模块无梯度即停止。真实源 batch10 独立审查显示全部模块梯度有限非零、峰值12.40 GiB；GPU 空闲阈值定向修正为14 GiB。N607命令、路径和commit b1a09fd21见 experiment.json；目标得分另行独立判断。
