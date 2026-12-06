# WiSig frozen DURA and two fusion B1 latency

## 测速预登记

固定合法 WiSig DURA v1、原 R17 和冻结 Tri 默认头，对相位保持 s4633 及重训已探索融合 s4697，在同一合法源 U 包测 B1 恢复 G 和 G＋F；DURA 单独路径作为同卡对照。12 次预热、40 次交错同步计时，报告中位数与 P95、完整唯一参数量及峰值 CUDA 分配；预加载 GPU 输入，G＋F 包含默认头与输出传回 CPU。GPU 可能同时有其他任务，必须披露负载条件；不读取目标信号或标签。执行路径、资源和停止规则见 experiment.json，commit `8de6538113fe5507166d39aa5be46fe315e1f821`。

- run_id：`20261129-phase1-wisig-fusion-b1-s2026114729-r01`
- group_id：`phase1-wisig-multiscene-development-screen`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Synchronized B1 G and G+F timing on one legal source U IQ packet; no target or TX truth read.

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
