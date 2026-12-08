# LoRa DURA R31 双分量监督的重抽可靠度加权

- run_id：`20261208-phase1-lora-dura-r31-residual-reliability-s2026120773-r01`
- group_id：`phase1-lora-dura-observation-residual`；类别：`cvs`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

冻结 R31 保相位展开。两路复残差分别用固定同包信道在 6 次独立重抽中的平均修正、以及当前修正减去该均值监督。用重抽均值方差估计两项分量监督的可靠度，统一从总误差转移权重。与并行固定分解版和共同匹配对照比较。部署输入为当前实收 IQ。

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

## 执行结论

真实源检查和七景输入准备均已完成。单臂可靠度版在建立优化器时尝试读取总修正臂，报错 `KeyError: 'total'`，未完成任何参数更新。修正优化器初始化后，原条件从 [r02](../20261208-phase1-lora-dura-r31-residual-reliability-s2026120773-r02/report.md) 重新执行。原目录保留。
