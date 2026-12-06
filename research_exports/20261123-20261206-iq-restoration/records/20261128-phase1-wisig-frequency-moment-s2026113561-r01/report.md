# WiSig source amplitude-phase moment frequency fusion

- run_id：`20261128-phase1-wisig-frequency-moment-s2026113561-r01`
- group_id：`phase1-wisig-paired-residual-consistency`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Continue fixed s3465 source-only frequency mixture with source IQ packet-level amplitude and phase moment preservation.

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

## 启动与数据权限

固定源 U s3465、DURA v1 和 R17，训练逐频混合时增加源 clean IQ 的归一化功率、四阶幅度、复三次矩和相邻样本复相关约束；不读取 F、TX、伪标签、V 或目标。目标之前固定的 s3465 为父版，最终固定 1500 源更新。矩损失两个针对性测试通过；独立真实权重源 U batch 16 首步检查通过，矩损失和独立梯度均有限非零，峰值显存 203328000 字节。N607 发布归档 VERIFIED、编译 PASS；dispatcher PID 258009，worker PID 258055，GPU 7，日志增长。固定目标筛查登记为 s3569。
