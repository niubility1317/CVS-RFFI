# LoRa DRIFT 原分离公式 PL0.6 与 200 轮

- run_id：`20261205-phase1-lora-drift-raw-pl060-e200-s2026092702-r09`
- group_id：`phase1-lora-drift-paper-separation`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

保留 DRIFT 原始损失，依据源域置信度调整普通 PL 阈值并延长训练，保持独立记录。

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

## 训练调整与源域依据

保留 DRIFT 原始负平方距离及 GRL、接收机中心约束，分离权重沿用 r06 的 0.0002。源域独立诊断显示 r06 选中模型在源 U 的 2048 条抽样中有 59 条置信度达到 0.6、没有达到 0.7；源 V 的 4000 条抽样中有 106 条达到 0.6，其中 90 条正确（84.91%）。样本有限，后者不作为目标伪标签准确率；r06 源 V 在第 75 至 99 轮由 157／500 提升到 200／500。

据此本行从零训练 200 轮，在最后 16 轮使用普通 PL0.6／权重 1；输入、seed、其他机制与源端星地 CE 不变。此前目标 benchmark 已暴露，本次调节仅由上述源域现象确定。真实源 L/U 和星地样本的 32 包 GPU smoke 覆盖 32 条 U 全接受及 checkpoint 回读，峰值 121082368 字节；正式阈值 0.6。12 项相关检查通过。

## N607 实际启动

发布 commit `752036c05f20e95559b0d3fd4b932cd09a45235c`；归档传输 VERIFIED、远端编译 PASS。控制器 PID 3357216、训练 PID 3357404、GPU4；真实源 32 包及全接受 PL smoke PASS，正式阈值 0.6，峰值显存 118746112 字节；训练日志增长。独立无窗口 scorer PID 19992。

## PL0.6 补充版冻结评分

按源域规则选择第 193 轮，完整源 L 1632／2800（58.29%）、源 V 5556／12000（46.30%）。冻结 30000 个目标 clean 包后独立评分，正确 14352 条，准确率 **47.84%**，Macro-F1 **45.88%**。所选 checkpoint 的 PL 接受／曝光为 10169／25200，完整训练为 18169／44800。此版本相对 r06 同时改变训练轮数和 PL 阈值，结果差异不归因于单一变更。
