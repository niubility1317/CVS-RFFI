# LoRa RIEI 优化器正则化单种子 PL

- run_id：`20261205-phase1-lora-riei-adamwd-pl-s2026092702-r07`
- group_id：`phase1-lora-riei-optimizer-adjustment`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

保留 RIEI 原交替解耦和全部损失，仅为两个 Adam 加入 0.0001 权重衰减。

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

## 训练调整与本地验证

本行沿用 RIEI 发射机／接收机分类、交替互独立和熵损失；两个 Adam 的权重衰减设为 0.0001，编码器每批仍按原流程交替更新两次。其余 2×256 输入、同 seed、星地 CE 和普通 PL 保持。源 L/U 与星地缓存 32 包本机 GPU smoke 覆盖 32 条 U 全接受及 checkpoint 回读，峰值显存 315427840 字节；正式 PL 阈值 0.95。独立 P0/P1 审查通过，14 项相关定向检查通过。目标 benchmark 此前已暴露。

## N607 实际启动

发布 commit `8ebd554bed89c414d8889661ebdfe5f7611d8cea`；归档传输 VERIFIED、远端编译 PASS。控制器 PID 3348412、训练 PID 3348751、GPU0；真实源 32 包及全接受 PL smoke PASS，峰值显存 274012160 字节，日志已增长。独立无窗口 scorer PID 1704。

## 单种子冻结评分

按源域规则选第 89 轮，完整源 L 2117／2800（75.61%）、源 V 7263／12000（60.53%）。冻结 30000 个目标 clean 包后独立评分，正确 16398 条，准确率 **54.66%**、Macro-F1 **53.55%**。所选模型的 PL 接受／曝光为 1037／14000；全部训练过程为 3573／44800。与原 Adam 迁移版的源 V 58.13%相比提高 2.39 个百分点，源训练和验证仍存在差距。
