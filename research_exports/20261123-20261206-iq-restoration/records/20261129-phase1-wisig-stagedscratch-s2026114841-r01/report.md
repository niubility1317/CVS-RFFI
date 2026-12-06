# wisig 三阶段从头融合训练

- run_id：`20261129-phase1-wisig-stagedscratch-s2026114841-r01`
- group_id：`phase1-staged-scratch-dura-real-gain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

Independently fit fresh anchor and physical branches to lawful source teachers, then jointly train real-gain fusion; fixed 3 x 3000 steps.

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

## 运行与测试衔接

N607 GPU 7 源训练已启动，PID 2286284；首个真实源批次通过各组件梯度检查。完整训练为固定三段各 3000 步。正式七景预测已由 [独立控制器](../20261129-phase1-wisig-stagedformal-s2026114857-r01/report.md) 等待最终冻结；[批量 1 时延测量](../20261129-phase1-wisig-staged-b1-s2026114873-r01/report.md) 在正式预测完成后运行。源损失仅作技术检查，识别性能以冻结后的独立正式评分为准。

[三阶段方案与完整矩阵预登记](../20261129-phase1-stagedscratch-r01/preregistration.md)。
